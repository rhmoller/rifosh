# 2026-12-04: two-tier keys and values (JetBrains' K2V1, here)

JetBrains (Junie Local, 2026-12-03) ran Inkling 2 Mini at 500K context on a 16 GB GPU by
keeping every key at ~2 bits and every value at ~1 bit next to the full cache, scanning the
small copy for each query's best keys and attending exactly to those. Most of their post is
about PCIe: streaming the chosen rows to VRAM, predicting them two layers early, an LRU. On
unified memory none of that applies; what is left is reading fewer bytes per step. At 128K
the 8 global visits read 4 GiB of f16 K/V a token (~27 of the 47.7 ms).

`rf_forward_options.tier_top` (0, exact, is the default) keeps the copy and lets global
attention read only each query's tier_top best keys by it, plus its newest RF_REL_EXTENT =
1024 (all the keys the relative bias reaches). `rf_forward_set_tier_top` switches between
the two at run time.

## Result

`bench_tier` on 173K tokens of llama.cpp's docs (markdown), tokenized by llama-tokenize: the
first C tokens with exact attention, then for 64 steps the same two tokens with the tier and
exactly, from the same caches; the first token's logits compared.

| context | top | top-1 agreement | KLD mean | KLD max |
|---|---|---|---|---|
| 16K | 1024 | 100% | 0.0007 | 0.010 |
| 64K | 256 | 96.9% | 0.0046 | 0.042 |
| 64K | 1024 | 96.9% | 0.0033 | 0.146 |
| 64K | 4096 | 100% | 0.0003 | 0.006 |
| 128K | 1024 | 95.3% | 0.0068 | 0.077 |
| 128K | 4096 | 100% | 0.0021 | 0.027 |

(64 steps each, at successive positions; 96.9% is 62 of 64. JetBrains report 97.8% and KLD
0.008 with top 1024 and their tail approximation, over 32K-384K. Exact attention predicts
the text 69-95% of the time over these runs, so the disagreements are on tokens the model
is unsure of; 64 steps is a small sample.)

ms per token, one token at a time (`bench_tier --reps`):

| context | exact | top 1024 | top 4096 |
|---|---|---|---|
| 64K (first version) | 34.1 | 26.3 | 27.2 |
| 128K | 47.0 | 28.5 | 30.0 |

At 128K top 4096 is 1.57x faster than exact with the same top-1 on all 64 steps. Short
context costs 20.4 ms, so ~8-10 ms at 128K is the tier: the scan reads 56 bytes a key and
head (0.46 GB over the 8 visits, ~2 ms at 240 GB/s), writes and re-reads a float score per
key and query (~0.1 GB), and attention reads its 5120 keys a query in every 256-key chunk
they fall in. Not profiled at 128K yet (filling 128K takes ~20 minutes).

*Guess:* it pays from ~16K up (at 16K: 24.9 exact, 23.8 top 4096).

Per call at 16K with top 4096, rocprofv3, after the fixes below: scan 73 us, select 13 us,
attention 191 us (top 4096 and the newest 1024 are a third of 16K keys, in every chunk).

Tuning:
- The select's radix passes took 100 us a call at 16K. Binning by the top 11 bits put
  nearly every score into 2-3 bins (same sign and exponent); bins now start at the highest
  bit in which a query's candidates differ, which did not help by itself. The cost was
  `find_bin`: one thread walking 2048 LDS bins with a loop-carried sum. Wave totals, then a
  shuffle suffix sum in the wave that holds the bin: 13 us.
- The tier was laid out [row][head], so a scan workgroup (one head) read 56 of every 448
  bytes: [head][row], 100 -> 73 us.
- A chunk no query of the batch reads now writes an empty partial and skips phases 2 and 3.

## How it works (`rf_tier.h`, `kernels/tier.hip`)

- **Store** (per token and KV head, after the f16 row is written): the key and the value are
  rotated by random signs and a Walsh-Hadamard transform (orthonormal, so dot products are
  kept and an outlying dimension is spread over all 128). The key becomes 2-bit codes of the
  Lloyd-Max quantizer for a normal variable (levels +-0.4528, +-1.5104 times the RMS, edge
  0.9816) and the least-squares scale for those codes; the value, its signs and mean
  magnitude. 56 bytes a key and head against 512.
- **Scan**: workgroup (KV head, 256 keys), the batch's queries rotated in LDS; a thread per
  key holds its 8 code words in registers. Per token, the workgroup builds a table in LDS for
  each of its 3 query heads: for each pair of dimensions, the 16 values of q's part of the
  dot product, one per 4-bit pair of codes. A key's score is then 64 lookups a head. Scores go
  to a buffer, -inf where a token of the batch does not see the key.
- **Select**: a workgroup per query finds its top-k threshold in two 11-bit radix passes over
  an order-preserving key of the scores (LDS histograms, integer atomics: deterministic).
  Keys above the threshold are the top k, give or take ties in the top 22 bits.
- **Attend**: `rf_attention` as before, with key j left out of query i unless it is among the
  newest `recent` or its score passes i's threshold. Each query's selection depends only on
  its own scores over its own keys, so batches still give each token its own bits
  (`two_tier_batches_give_the_bits_of_single_tokens`). The old keys (past every query's
  newest `recent` and the bias) go to a kernel of their own that reads only the keys taken
  (below). With every key selected the result is the exact one to float rounding, no longer
  bit for bit.
- **Tail** (`rf_tier_tail`, `tier_tail` / `rf_forward_set_tier_tail`, below): what the
  keys left out would add, from the tier alone.

## The tail

The keys a query leaves out still carry weight. `rf_tier_tail` adds it back from the tier:
logit = the scan's score - sink (no relative bias reaches past the newest 1024), value =
v_scale x the signs, rotated back. Its result has the layout of an attention chunk's
partial (sums, max, sum of weights), and `rf_attention`'s combine adds it after the exact
chunks (`rf_attention_args.tail`). Per query, at fixed chunk positions: batches still give
each token its own bits.

`bench_tier` now compares the tier, the tier and tail, and exact attention at the same
positions (64 steps; prefill by `rf_forward_prefill`, so 128K fills in 2.7 minutes, not 20):

| context | top | KLD mean | KLD max | top-1 | with tail: KLD mean | max | top-1 |
|---|---|---|---|---|---|---|---|
| 32K | 256 | 0.0059 | 0.043 | 96.9% | 0.0021 | 0.016 | 96.9% |
| 32K | 1024 | 0.00024 | 0.0049 | 100% | 0.00008 | 0.0020 | 100% |
| 128K | 1024 | 0.0055 | 0.042 | 100% | 0.0020 | 0.012 | 98.4% |
| 128K | 4096 | 0.0021 | 0.012 | 100% | 0.0010 | 0.0085 | 100% |

The tail cuts KLD 2-3x (the one top-1 loss at 128K/1024 is a near tie: KLD max 0.012).
ms a token at 128K: exact 46.7; top 1024 27.1, with tail 28.8; top 4096 28.5, with tail
30.3. So top 1024 + tail matches top 4096 alone at the same cost, and top 4096 + tail
halves its KLD for 1.8 ms.

What the variants measured (32K, KLD mean, top 256 / top 1024): no tail 0.0059 / 0.00024;
only the tail's weight in the denominator 0.0064 / 0.00020 (the values matter); each
1024-key chunk's mean value 0.0038 / 0.00012; per-key signs 0.0021 / 0.00008.

### Making it cheap: 6.2 -> 1.7 ms a token at 128K

A call reads the scores (4 bytes a key and query head) and each key's value scale and signs
(20 bytes a key and KV head): 34 MB at 128K, ~140 us at 240 GB/s. Steps:

1. First version, a thread per (head, dimension) walking 1024 keys with the signs in LDS:
   0.78 ms a call.
2. The tier split into a key part and a value part, then into word planes (word w of every
   row together, so a wave's loads are consecutive): the scan reads 36 of the 56 bytes
   (-1.3 ms a token at 128K), the tail 20.
3. The signs stored transposed: a word holds one dimension's signs of 32 keys (even keys in
   bits 0-7 of a half-word, odd in 16-23), so two shifts make a pair of f16 +-1. The store
   sets or clears its key's bit with an atomic (each bit is one row's, so the result does
   not depend on order, and a rewritten row clears its stale bit).
4. Sums on WMMA (weights as A, a row a head; signs as B): no faster than `v_dot2_f32_f16`
   on the VALU, since A has 3 useful rows of 16. Kept the dot products: a lane per
   dimension, three accumulators, a pair of keys an instruction.
5. The signs straight to registers at the start (16 words a lane, the loop unrolled so they
   stay registers), behind the score loads, instead of staged in LDS: 241 -> 189 us a call.
6. The combine reads every chunk's max and sum at once (was a serial loop): 13.6 -> 3.3 us at
   32K.

A cutoff leaves out keys more than 16 below the threshold's score (each weighs < e^-16 of
any key taken, so all together < (keys / top) e^-16 of those, 1.4e-5 at 128K / 1024). On real
text it removes almost nothing: 99% of tail keys are within 16 of the threshold. The tail
is dense.

## The scan by table lookup (2026-12-05)

The scan was ~100 GB/s: per key and query head, 128 multiply-adds of a decoded level. Now the
workgroup builds, per token and query head, a table in LDS: for each of the 64 pairs of
dimensions, q's part of the dot product for each of the 16 values of the pair's 4-bit codes
(16 floats a pair, so a wave's lookups of one pair fall on distinct banks). A key's score is
then 64 lookups and adds a head instead of 128 multiply-adds. The code words are loaded once
into registers for all tokens of the batch. The sum runs in another order (pairs first, then
8 pairs a word, then the words), so the scores change by float rounding. The scan test
(within 1e-6 of the host's double sum) still passes. Each token's tables are its own, so
batches still give each token its own bits (`test_forward_batch`).

`bench_tier`, 64K context, top 1024, rocprofv3 us a call: scan T = 1 146.6 -> 108.5, T = 2
262.2 -> 196.3. ms a token: top 1024 24.11 -> 23.80, with tail 25.10 -> 24.74 (exact 31.5).
Fidelity over the 2 steps unchanged (KLD mean 0.00172). 128K not measured this time.

Also tried, not kept: the tail kernel's score, value-scale and sign loads made for every
lane (in-range index, then a select) instead of under a branch: 129.8 -> 128.0 us, noise.

## The old keys on their own (2026-12-05)

In a decode step at 64K, top 1024, each global visit's `rf_attention` took 246 us: 8 heads x
257 chunks of 256 keys, a workgroup each. The keys a query takes are spread over every
chunk, so nearly every workgroup ran its whole chain (q in, scores, the taken keys, the
softmax, the values, the partial, the counter) for a few keys. ~6 workgroups fit a WGP
(18.9 KB of LDS, 112 VGPRs), each lives ~13 us. Stubbing out parts: setup and scores ~69
us, the key loads ~54, the softmax and values ~69. Things that did not help: reading only
the taken values (246 -> 190 us, kept for a while), 4 or 8 chunks a workgroup one after the
other (190 -> 184), their value loads 4 at a time (no change).

`sparse_attention_kernel<T>` now takes the keys before `n_keys - max(recent, extent)`
(old for every query of the batch, no bias), 2048 a workgroup:

1. the scores of all 2048 at once (8 loads a thread a query), a ballot per 256, and a list
   in LDS of the keys some query takes, in position order, with a bit per query;
2. thread k: entry k's logits (a dot product a query), each query's max over the range;
3. rounds of 256 entries: the weights into LDS, then thread (part, pair) adds up the values
   of the entries whose *position* is part mod 4, in order, 4 loads in flight; the parts
   added as (0 + 2) + (1 + 3), as attention_kernel does.

It leaves one partial per query in the range's first chunk's place (the other 7 empty), and
`attention_kernel` does the rest of the chunks (`attention_plan.first`) and the combine, as
before. A key another query of the batch takes adds an exact 0 to a query's sums, in a place
that moves no other term (each part's sum runs in position order, and the part is chosen by
position, not by place in the list): each token still gets its own bits. `test_batch` checks
this with thresholds that take all, half, a few and hardly any old keys (lists past 256,
ranges of 1, 3 and 8 chunks).

The key loop fully unrolled (16 loads of 16 bytes) spilled to scratch (256 VGPRs): 8 at a
time does not.

At 64K, top 1024, rocprofv3: the global visit's attention 246 us -> 76 (sparse) + 36 (the
newest chunks and the combine). `bench_tier --reps 30`, old and new binaries alternated:
top 1024 23.32 -> 22.45 ms a token, with tail 24.36 -> 23.51 (exact 31.4). At 128K (20 reps):
top 1024 25.59 -> 24.18, with tail 27.43 -> 25.99 (exact 42.1-42.7). Fidelity over the 2
steps the same to the printed digits. A mutation that picks the part by place in the list
(`k % 4`) fails `test_batch` (tokens 1 and 3 differ).

## The select's loads, 8 at a time (2026-12-05)

The select's three passes over a query's scores (the range, two histograms) each loaded one
score a thread and waited for it (`global_load_b32`, `s_waitcnt vmcnt(0)`) before the next:
64 round trips a thread at 64K. Now 8 loads go out first (past the candidates, score 0 read
and left out). Min, max and integer counts do not depend on order: the same thresholds.
`bench_tier` at 64K, rocprofv3, mean over the same 224 calls (T = 1 and 2): 50.2 -> 38.8 us.

## A second text, the CLI, and prefill (2026-12-05)

`rifosh tokenize MODEL FILE` prints a file's token ids, comma-separated (bench_tier's
TOKENS). The second text is rifosh's own sources (src, kernels, tests, bench concatenated,
1.1 MB, 437K tokens). `bench_tier`, 64 steps:

| context | top | KLD mean | KLD max | top-1 | with tail: KLD mean | max | top-1 |
|---|---|---|---|---|---|---|---|
| 32K | 256 | 0.00009 | 0.0010 | 98.4% | 0.00006 | 0.0008 | 100% |
| 32K | 1024 | 0.00007 | 0.0009 | 100% | 0.00004 | 0.0005 | 100% |
| 32K | 4096 | 0.00002 | 0.0005 | 100% | 0.00002 | 0.0004 | 100% |
| 128K | 256 | 0.0094 | 0.052 | 95.3% | 0.0034 | 0.024 | 98.4% |
| 128K | 1024 | 0.0014 | 0.029 | 100% | 0.00065 | 0.014 | 100% |
| 128K | 4096 | 0.0029 | 0.018 | 100% | 0.0014 | 0.014 | 100% |

Code keeps closer to exact attention than the markdown at 32K; at 128K top 1024 + tail is
100% on both texts' 64 steps (markdown 98.4% with one near tie). (128K top 4096 above top
1024 in KLD: different positions per run, as in the table at the top; 64 steps.)

`rifosh generate` takes `--tier-top K` and `--tier-tail`, and prompts up to
RF_ATTENTION_MAX_KEYS tokens (was 4096). The first try showed what bench_tier hides (it
fills the context exactly, then turns the tier on): with the tier from the start, prefill
went tile by tile through scan, select and tail, 575 tok/s on a 37K-token prompt against 1390.
Prefill batches (more than RF_BATCH_MAX tokens) now attend exactly with the tier on and
fill it all the same; the tier is for decoding. On that prompt (the first 100 KB of the
sources), 48 tokens: exact 26.24 ms a token, tier 1024 + tail 22.17, the same text. With the
drafter: 13.85 -> 13.43 ms a token, the same text and drafts accepted (47 of 52).

Still opt-in: two texts, 64 steps each, is a small sample for a default that changes output.

## Tests

- `test_tier`: the rotation is orthonormal; codes and scales against the host (all but
  near-edge codes equal; the codes keep >85% of the energy); scan logits against the host
  to float rounding of the terms; thresholds select at least k and fewer than k lie above
  the threshold's bin, with ties and a tight cluster; the tail against the host (rows put
  together from the planes, rotated back by R^T): max and weight sums exact to float, sums
  to the f16 weights' 1e-3, with the cutoff, chunks, no tail, and batches; bad arguments.
- `test_ops`: attention with random scores and thresholds against the reference that leaves
  the same keys out (3000 and 20001 keys), and with a random tail (some heads none).
- `test_forward_batch`: two-tier batches give the bits of single tokens and differ from
  exact attention; the same with the tail, which changes them again.

## Things that went wrong

- The scan decoded code 2 as an outer level. The store test passed (it decodes on the host),
  the scan test caught it: every score was off.
- The first timing wait loop matched its own command line (`pgrep -f`), so it never ended.

## Next

- The scan at 64K is ~108 us a call by table lookup (was ~147); the select ~50 us (one
  workgroup a query head, three passes over its scores); the tail ~128 us, about twice its
  bytes' time at the bus.
- Scores in f16, or the select's first histogram fused into the scan, to cut the score
  traffic (written once, read by the select twice and by the tail).
- The tail into the old-keys attention kernel, which already reads the scores, bounded
  first (2026-12-05, 64K, top 1024, rocprofv3): the tail with its score loads replaced by a
  value made from the index takes 111.5 us a call against 127.6. So fusing saves at most
  those ~16 us and a launch, ~0.15-0.2 ms of a 23.9 ms token, while the fused kernel takes
  on the other ~110 us of sign loads and dot products. Not done. (`store_kernel`'s 73 us mean
  in that profile is prefill's 2048-row stores, 165 us each; a decode store is 3 us.)
- More texts before making the tier a default past some context.

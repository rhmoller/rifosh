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
  key decodes its codes once for all of them. Scores go to a buffer, -inf where a token of
  the batch does not see the key.
- **Select**: a workgroup per query finds its top-k threshold in two 11-bit radix passes over
  an order-preserving key of the scores (LDS histograms, integer atomics: deterministic).
  Keys above the threshold are the top k, give or take ties in the top 22 bits.
- **Attend**: `rf_attention` as before, with key j left out of query i unless it is among the
  newest `recent` or its score passes i's threshold. Each query's selection depends only on
  its own scores over its own keys, so batches still give each token its own bits
  (`two_tier_batches_give_the_bits_of_single_tokens`), and with every key selected the
  result is the exact result.
- The values' tier is kept but not read yet: JetBrains approximate the tail (the keys left
  out) from it; here the tail is dropped.

## Tests

- `test_tier`: the rotation is orthonormal; codes and scales against the host (all but
  near-edge codes equal; the codes keep >85% of the energy); scan logits against the host
  to float rounding of the terms; thresholds select at least k and fewer than k lie above
  the threshold's bin, with ties and a tight cluster; bad arguments.
- `test_ops`: attention with random scores and thresholds against the reference that leaves
  the same keys out (3000 and 20001 keys).
- `test_forward_batch`: two-tier batches give the bits of single tokens and differ from
  exact attention.

## Things that went wrong

- The scan decoded code 2 as an outer level. The store test passed (it decodes on the host),
  the scan test caught it: every score was off.
- The first timing wait loop matched its own command line (`pgrep -f`), so it never ended.

## Next

- Approximate the tail from the 1-bit values, as JetBrains do, and see whether KLD drops.
- Scan scores in f16, or fused with the select's first histogram, to cut the score traffic.

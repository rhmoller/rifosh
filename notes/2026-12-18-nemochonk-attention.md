# NemoChonk's attention at long context (2026-12-18)

The first item of the backlog after [end to end](2026-12-18-nemochonk-engine.md): at a
9033-token context decode was 15.7 tok/s against 31, and a prompt that long 476 tok/s.
Attention was one kernel: a workgroup per query head and token, its 256 threads scoring
every position into scratch, then each thread summing one dim over every position in turn.
A token's decode was 16 workgroups. Its scores took 4 GiB of scratch at the server's 131072
context.

Now `src/kernels/nemochonk_attention.hip` has two kernels:

- `rf_nemochonk_attention`, for single tokens and batches, in f32 as before: a token's
  positions in tiles of 64, the tiles in up to 128 runs, a workgroup a run. Its waves score
  a tile for all 16 heads at once (a lane holds 8 dims of a key and of each head's q; the 16
  sums go over the wave in 16 shuffles by halving, where 16 wave sums take 80), then wave w
  runs the online softmax and V's weighted sum for heads w and w + 8, V staged in LDS. A
  second launch merges a token's runs in order. A token's runs depend on its own count of
  positions alone, so a token gets the same bits in any batch: the batch test still holds bit
  for bit. Scratch: 34 MB for 8 tokens, whatever the context.
- `rf_nemochonk_attention_prefill`, for a prefill pass (more than 8 tokens, without
  `llama_rounding`): MQA flash attention on the 16x16x16 f16 matrix instructions, as
  Inkling's: 4 query heads of 16 tokens a workgroup, K and V in LDS 16 keys at a time, q and
  the softmax weights rounded to f16 into the products.

## Measured

`time_ctx` (a scratch program, not in the tree): for each context N a forward pass with
`max_context` N + 64 and `max_tokens` 512, `rf_nemochonk_forward_prompt` of N tokens (ids
1000 + (7919 i mod 50000)), then 4 batches of 8 and 16 single tokens. Release, 2026-12-18,
nothing else on the GPU; one run (the 512 row is the first pass of the process, cold).

| Context | Prefill before | after | Batch of 8, ms a token, before | after | Token before | after |
|---|---|---|---|---|---|---|
| 512 | 821 tok/s | 795 | 11.5 | 11.3 | 33.6 ms (29.7 tok/s) | 32.3 (31.0) |
| 2048 | 829 | 845 | 12.2 | 11.4 | 38.6 (25.9) | 32.3 (31.0) |
| 8192 | 524 | 818 | 15.6 | 11.8 | 59.7 (16.7) | 32.7 (30.6) |
| 16384 | 334 | 807 | 18.3 | 12.3 | 87.4 (11.4) | 33.1 (30.2) |
| 32768 | | 772 | | 13.3 | | 34.2 (29.3) |

The greedy next tokens after the prompt are the same as before at 2048, 8192 and 16384; at
512, where the whole prompt is one prefill pass, it changed (1505 to 1266): these prompts
are arbitrary ids, and f16 q and weights move near ties.

`rifosh serve` with the same 9033-token request as the end-to-end entry (a C file and a
question about it): the prompt in 10.69 s (845 tok/s; 18.97 s before), then 435 tokens at
29.5 tok/s (15.7 before). The answer was right.

`bench_nemochonk` has two new parts (in `tools/bench.sh`, baseline added, the slower of two
runs): `attention_16k`, the decode kernel of the 8 MQA layers at 16384 positions, 1316-1363
us a token, 98.5-102.0 GB/s of K and V; `prefill_8k`, the prefill kernel for 512 tokens
after 8192 positions in the 8 layers, 61.4-61.6 ms a pass.

The table above is the kernel before clang-tidy had it split into functions (its complexity
56 of 25): 231 VGPRs then, 212 after, and `attention_16k` 1562-1565 us before. `time_ctx` at
16384 after the split: decode 33.07 ms a token, prefill 878 tok/s (the first pass of the
process).

## The bits

- `test_nemochonk_golden`: `kqv_out` still 2.67e-5 worst against llama.cpp's dump on its
  inputs (the decode kernel's sums in another order). A prefill of 40 tokens against
  batches: KL divergence 3.05e-8 (9.8e-8 before), the same next token; bound 1e-6.
- `test_nemochonk_ops`: the decode kernel against a double reference over 1, 37, 300 and
  9001 positions (one tile to more tiles than runs), 3 heads of 200 and 16 of 256, a pass
  of 3 tokens each bit for bit as alone. The model's shape needed the relative error's floor
  at 0.1 where 3 x 200 keeps 1e-2: an output of -0.008, a sum of terms up to 2, is 1.1e-7
  off (two units in the last place of the terms), 1.1e-5 of 1e-2. The prefill kernel
  against the same reference on 1 to 70 tokens after 1 to 1000 positions: within 5e-3
  relative (floor 0.1). Bad arguments for both.

The prefill kernel uses all 256 VGPRs, without scratch (`kernels.no_scratch`): the gate's
note lists it as near spilling. q waits in LDS; the output, 16 heads' 256 dims as 16
fragments, takes 128.

## Dead ends

- Runs: 64, 128, 256 and 512 at most a token gave 1669, 1574, 1791 and 1787 us for
  `attention_16k` (the kernel before the split). 128 kept.
- More loads in flight in the decode kernel (a tile's 8 keys and 8 values a wave loaded
  before use, or keys in two halves of 4): 255-256 VGPRs, 144 bytes of scratch, 3.4-3.5 ms.
  q takes 128 registers (16 heads x 8 dims a lane). A key loaded one position ahead: 232
  VGPRs, 1680 us. The plain loop kept.

## Open

- The decode kernel reads K and V at ~100 GB/s: at 16384 positions 1.3 ms of a 33 ms token,
  0.6 ms at 220 GB/s. q in LDS, or the matrix instructions with q split in two f16s (hi and
  lo, for f32's precision), would free the registers. Not tried: at 16k it is ~3% of a token.
- Decode at short context: 32.3 ms a token reads ~5.5 GB of weights (2.0 GB of GDP's
  products, 0.82 the output, 0.89 the routed experts, 0.71 the shared experts, ...), so
  ~25 ms at 220 GB/s. 1037 launches a token (counted by wrapping `hipLaunchKernel`); at
  ~2.6 us of gap each (LEARNINGS), ~2.7 ms. Next.
- DSA past 2048 positions, unchanged.

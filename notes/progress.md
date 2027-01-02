# Progress

Last updated 2027-01-02.

## Goal

Fast, exact local LLM and VLM inference on Strix Halo (`gfx1151`, 128 GB unified memory) with
llama.cpp's output and as many tokens per second as the ~240 GB/s memory bus allows
(LEARNINGS.md 3.1). Currently serves four model families in stock GGUF (Inkling 2 Mini, Qwen4
35B-A3B, NemoChonk Nano 95B-A7B Preview, and Muse Glimmer 1.5 30B) plus EXL3 checkpoints for
Muse Glimmer 1.5 30B, Inkling 2 Mini, and Qwen4 35B-A3B.

## Decode budget

Where a decode token's time goes, by kernel, from a `rocprofv3` trace
(`tools/budget.py --rows tools/budget/<model>.rows --tokens 120 -- rifosh generate MODEL -p
"The capital of France is" -n 128`, release, 2026-12-11,
[entry](2026-12-11-architecture-leftovers.md#4-one-budget-table)). The span is under the
profiler; `rifosh generate` without it: Inkling 18.92 ms a token, Qwen4 16.16 ms. The bus
allows Inkling's 3262 MiB a token in 14.25 ms (LEARNINGS.md 3) and Qwen4's in ~11.4-12.2
([backlog](backlog.md#qwen4-decode-164-ms-a-token-plain-the-bus-allows-114-122)).

Inkling 2 Mini, stock Q4_K_M:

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

The table it replaces, Inkling's by part of the model with each part's bytes (2026-12-04, 865
launches a token), is kept in [the entry](2026-12-11-architecture-leftovers.md#4-one-budget-table).

## Done

- Build, sanitizers, static analysis, fuzzing, coverage and the gate (`tools/check.sh`).
  [Entry](2026-12-03-scaffold-and-baselines.md).
- GPU read bandwidth measured: ~240 GB/s on every kind of memory.
- Golden dumps from llama.cpp's CPU backend, and a model-tier test that checks their structure.
- Q4_K MoE matvec kernel for decode (gate+up), 211–215 GB/s on the decode shape.
- `rf_quant`: CPU dequantizers and reference matvec for Q4_K, Q8_0 and Q5_0, checked against
  gguf-py.
- Q8_0 and Q5_0 MoE matvec kernels (down), 206 GB/s over a token's 48 visits; the kernels
  alone run at 231.5 and 220.6 GB/s.
- GGUF reader (`rf_gguf`), fuzzed, checked against gguf-py and the real model file.
  [Entry](2026-12-03-gguf-reader-and-golden-moe.md).
- Expert matmuls checked against llama.cpp over a whole golden dump. On the input rounded as
  llama.cpp rounds it, our CPU reference and GPU kernels match to ~1e-7 of Σ|w·x|, so the
  formats are read exactly. On the f32 input they differ from llama.cpp by 0.6% (gate+up) and
  1% (down) RMS: llama.cpp's input quantization, not our error.

- MoE fused to two kernels per visit: SITU in the gate+up kernel's epilogue (free), the
  router-weighted sum in down (~1%). SITU staged into down's LDS cost 40% and was dropped.
  Checked bit for bit (CPU) and to 1.5e-7 (GPU) against llama.cpp's `ffn_moe_out`.
  [Entry](2026-12-04-moe-fusion.md).

- **The whole model runs** on the GPU, from token ids to logits (`rf_forward`, `rifosh generate`).
  It picks llama.cpp's greedy token at all three golden steps, in f32 and with llama.cpp's
  rounding. With llama.cpp's own inputs fed back in, every traced op of all 336 visits
  matches to ~1e-7, apart from rare rounding flips. Mutation checks show the teacher-forced
  test catches bugs that still give the right tokens. Decode runs at 38.8 tok/s.
  [Entry](2026-12-04-whole-model.md).

- **Depth mix 3.4× faster** (2.03 → 0.59 ms per token; decode 38.8 → 40.8 tok/s). One read
  of all states into registers instead of a pass per state. f64 sums replaced by float pairs,
  which round the same: gfx1151's f64 rate was most of the remaining time. Bit-identical to
  the first version. An FMA that HIP's `-ffp-contract=fast` had fused, where ggml rounds, is
  now pinned by tests. [Entry](2026-12-04-mix-kernel.md).

- **rms_norm 2.4× faster** (1.76 → 0.73 ms per token; decode 42.3 tok/s), the mix's fix
  carried over: one read, a float-pair sum, one reduction. Checked bit for bit against
  ggml's order. [Entry](2026-12-04-rms-norm-kernel.md).

- **Launches fused, 1677 → 865 per token** (decode 42.3 → 50.9 tok/s): loop controller in
  two kernels, all dense Q4_K projections of a visit in one, the attention inputs'
  post-processing in one, mix+norm, attention+gate, conv+add, matvec+router. All but the
  controller give the same bits as the separate calls (`test_fused.c`), which found an FMA
  contraction in conv+add that the golden test could not see. The remaining gap is
  GPU-side; HIP graphs would save ~6%. [Entry](2026-12-04-launch-fusion.md).

- **Batched forward pass**: `rf_forward_batch` runs up to 8 tokens per weight read, giving
  each token the same bits as running alone, and `rf_forward_rewind` drops a rejected tail
  (conv histories restored from a backup). 8 tokens cost 2.64× one; 2 cost 1.34×. Real text
  shares experts between neighbours (41% distinct at 8 tokens), so the MoE reads each
  distinct expert once. A scratch-memory bug that slowed the *other* kernels by 8–10% is now
  caught by a test. The CLI prefills in batches and argmaxes on the GPU.
  [Entry](2026-12-04-batched-forward.md).

- **Speculative decoding with DSpark** (`--draft FILE`): 49.5 → 84.5 tok/s on Python, 102.7
  on JSON, and no worse than plain on prose (51.1). With 3 fixed drafts, as llama.cpp
  runs it by default, rifosh does 70.1 on Python where llama.cpp does 62.1 (43.9 plain). The
  output is the greedy output (tested). Acceptance equals llama.cpp's on two prompts, the
  main evidence that the drafter is right. Up to 7 drafts, cut at the first one the drafter
  gives less than 0.8, and a backoff that leaves the drafter out on text it cannot predict.
  [Entry](2026-12-04-dspark-drafter.md).

- **Long context**: attention split by keys in chunks of 256, each read once per batch, with
  a combine that keeps each token's bits; the 40 window visits keep rings of 1032 rows. Up
  to 1M keys (was 16384). Decode at 8K: 42.3 → 22.6 ms (batch of 8: 133.8 → 61.5); 128K:
  47.7 ms; 512K: 127 ms. [Entry](2026-12-04-long-context-attention.md).
  Later, values and bias rows loaded with the keys when 128+ workgroups run: 30K 25.7 → 24.9,
  128K 45.8 → 42.0 ms a token, same bits.
  [Entry](2026-12-04-long-context-attention.md#values-loaded-with-the-keys-2026-12-05).

- **Two-tier KV** (JetBrains' K2V1, opt-in: `tier_top`): every global key also kept as 2-bit
  rotated codes; global attention reads only each query's top k by them plus its newest
  1024 keys, still bit for bit the same in a batch as alone. At 128K
  with top 4096: 47.0 → 30.0 ms a token, top-1 the same as exact on 64 of 64 steps
  (KLD 0.002); top 1024: 28.5 ms, 95.3%. The tail (`tier_tail`): the keys left out added
  back from the 1-bit values, KLD 2-3x lower for 1.7 ms at 128K (top 4096: 0.0010).
- **Prefill on WMMA**: `rf_forward_prefill` (up to 512 tokens), dense and expert products on
  the f16 matrix instructions, the rest 8 tokens a launch. 140 → 502 tok/s (llama.cpp ROCm:
  971); router, controllers and convolution in one launch a batch: 643; attention in one: 688; attention on WMMA: 815; packed dequantization: +8%; the last launches a visit, Q6_K on WMMA: 1058 (llama.cpp 936 at 2048 tokens); batches of 2048: 1235. [Entry](2026-12-04-prefill.md).
- **A token's experts in one launch** (`rf_moe_decode`): router, gate+up and down as phases
  of one kernel that wait on counters, the same bits as the three kernels: 20.0 → 19.65 ms a
  token, 96 fewer launches. A whole token in a HIP graph saves nothing (the gaps are on the
  GPU). Batches stay four launches: fused, they ran 1-3% slower (waits, registers). The
  router reads its row once for a batch and routes the tokens together: 36.7 → 15.7 us at
  n = 8 (a batch of 8 52.0 → 51.0 ms; prefill 1291 → 1325 tok/s).
  [Entry](2026-12-04-moe-decode-launches.md).
- **Tokenizer**: `rf_tokenize` gives llama.cpp's ids (GPT-4o regex as llama.cpp runs it,
  byte-level BPE, special tokens); `rifosh generate -p TEXT` / `-f FILE`. Every id the same
  as llama-tokenize on 120 fixture texts and ~500 more during development; fuzzed.
  [Entry](2026-12-04-tokenizer.md).
- **Contraction policy**: C and HIP compile with `-ffp-contract=on` (fuse within an
  expression, as written), not HIP's `fast` or gcc's `off`. No speed change; teacher-forced
  golden errors identical. [Entry](2026-12-04-fp-contract.md).
- **Long golden dumps**: 1714 steps of llama.cpp (`--top 16`), a 1584-token prompt and a
  1200-step decode across position 1024. Teacher-forced and free running, rifosh differs
  only at near ties (llama.cpp margin < 0.61), and its error past 1024 is the error before
  it; dropping even the oldest 8 window keys trips the test (`test_forward_long`).
  [Entry](2026-12-04-long-golden.md).
- **Dense Q4_K batches, two rows per lane group**: with T tokens the input reads (4 bytes
  per weight per token, per row) bound the kernel, not the weights. For T >= 3, each 8 lanes
  compute two rows from one read, with each token's input sums shared in LDS. The plan is
  chosen per T: T = 4 127 → 172 GB/s, T = 8 101 → 114, same bits. Batches 1-2.5% faster
  (n = 8 51.07 → 49.90 ms). The grouped MoE gate+up kernel likewise from 4 tokens on: n = 8
  → 49.01 ms, n = 7 46.04 → 45.33. Q6_K (the output, which verification runs on the whole
  batch) with 2-3 rows per wave: T = 8 113 → 153 GB/s, n = 8 → 47.49 ms. Speculative decoding
  on Python 84.5 → 89.7 tok/s. The grouped down kernels take 14-row tiles (one pair per
  thread, where 16 rows left a 32-thread second pass): n = 8 48.04 → 47.23 ms, Python
  90.2 tok/s. Loop controllers with one token per workgroup row (the weights' repeats from
  the cache) and every load first: 34.8 → 26.5 µs at T = 8, n = 8 → 46.30 ms, Python
  91.1 tok/s, prefill 1356 → 1380 tok/s. Then each controller in one launch (counters, as
  rf_moe_decode): a token 19.67 → 19.46 ms, plain decode 51.2 tok/s, speculative 91.7.
  A batch's routing by wave-wide argmax per token: n = 8 → 45.88 ms.
  The rms_norm after each controller as its third phase: a token → 19.31 ms, plain 51.5
  tok/s.
  The drafter's Markov head w2 as Q8_0, quantized at load: the pick 524 → 324 µs a step,
  the same drafts accepted on five prompts, speculative 92.3 → 93.9 tok/s on the Python
  prompt.
  The experts' weighted sum in the convolution after it, one launch a visit fewer: ~0.1 ms a
  batch. The 6.8 µs gaps follow from the previous kernel's length (> ~60 µs), not its
  writes.
  The output projection's inputs staged in LDS from 5 tokens, weights read as global:
  T = 7 167 → 187 GB/s (the drafter's base logits every round), n = 8 → 45.38 ms;
  speculative 95.0 tok/s on the Python prompt.
  The drafter's Q8_0 matvec, three rows a wave from 2 tokens: 170-176 → 174-192 GB/s at
  T = 8. The same staging in the Q4_K segments was slower and is not in.
  [Entry](2026-12-04-batch-segments.md).
- **Depth mix loads up front** (no branch per load, no argument reload per state): the
  normed mix 2.5-3.6 µs faster a call, a token 19.33 → 19.08 ms.
  [Entry](2026-12-04-mix-kernel.md#later-every-load-up-front-2026-12-05).
  The Markov pick likewise: 327 → 276 µs a step, a block of 7 drafts 6.35 → 6.06 ms;
  speculative code 95.8, C 81.3, JSON 120.8, prose 52.9, France 51.1 tok/s.
  [Entry](2026-12-04-batch-segments.md#the-markov-pick-loads-up-front-2026-12-05).
- **Prefill loop controllers as tiled FP32 products** (past RF_BATCH_MAX tokens; batches
  and decode unchanged): 1.27 + 1.04 → 0.44 + 0.44 ms a call at 2048 tokens, prefill
  1374 → 1516 tok/s, KLD against batches of 8 unchanged.
  [Entry](2026-12-04-prefill.md#the-loop-controllers-as-tiled-products).
  The dense GEMM in token tiles of 48 instead of 64 (more workgroups a WGP): 1516 → 1543
  tok/s, same bits. Measured WMMA peak 47-50 TFLOPS; the GEMMs run at ~42-50% of it.
  [Entry](2026-12-04-prefill.md#dense-token-tiles-and-the-wmma-ceiling).
  The expert sort 8 threads an expert over runs of the picks: 0.72 → 0.27 ms a call, prefill
  → 1582 tok/s. [Entry](2026-12-04-prefill.md#the-expert-sort).
  The expert GEMMs decode half of each WMMA fragment a half-wave and swap halves with
  `v_permlanex16` (each half-wave uses its own A and B, probed): gate+up 402 → 373, down
  273 → 260 ms a 2048-token prefill, 1582 → 1631 tok/s. The dense kernel lost with it (its B
  reads doubled). [Entry](2026-12-04-prefill.md#half-fragments-for-the-experts-2026-12-05).
  The dense GEMM with two row groups a wave (each input fragment feeds both): 211 → 200 ms,
  same sums; 2048 tokens ~1638 tok/s, 512 1350, 4096 1603.
  [Entry](2026-12-04-prefill.md#two-row-groups-in-the-dense-kernel-2026-12-05).
  The Q5_0 down kernel likewise (146 → 132 ms; Q8_0 lost with it and is unchanged): 2048
  tokens ~1663 tok/s. Prefill attention's relative bias is ~44 of its 145 ms (VALU), not
  its loads. [Entry](2026-12-04-prefill.md#row-groups-for-the-expert-kernels-and-the-attention-bias-2026-12-05).
- Prefill GEMM inputs as f16, loaded a block ahead into registers (pinned there against the
  compiler) and branch-free; gate+up writes f16 for the down kernels, prefill attention its
  gated output as f16 for the output projection. Same sums. Kernels 1290 → ~1210 ms per 2048
  tokens: ~1740 tok/s. [Entry](2026-12-04-prefill.md#the-inputs-f16-a-block-ahead-2026-12-05).
- **Decode audit fixes**: the DeltaNet recurrence split over 4x the workgroups, decode
  attention in equal chunks of what QSA keeps, and QSA's scoring and selection without
  serialized loads: 25.5K-token decode 50.1 -> 55.9 tok/s.
- **Benchmarks for Qwen4 and the fused kernels** (`bench_qwen4`; `decode` in `bench_moe`,
  `control_fused` in `bench_ops`): the baseline had 24 metrics, all of Inkling's unfused
  kernels, and has 34. Seven Qwen4 kernels got tests of their own.
- **The scratch check reads the kernels the build links**: it compiled the sources again,
  always as release does, and so missed 17 kernels with scratch in the gcc preset and 32 in
  the Debug presets; now every preset checks its own (and the gcc preset's have none). The
  audit's findings are taken one by one in [its notes](2026-12-06-audit.md).
- **Qwen4's routers read as BF16**: the file's F32 routers are BF16 values, so decode reads
  them at half the bytes for the same bits: 16.77 → 16.59 ms a token. Q8_0 for the BF16
  mixers was measured (KLD 1.3e-2, 4% of top picks change) and rejected.
  [Notes](2026-12-06-audit.md#finding-2-fewer-bytes-for-qwen4s-mixers-and-routers).
- **Inkling's q, k and v controllers read as BF16**: their F32 weights are BF16 values too.
  Three controllers in one launch wait for memory, so half the bytes pays there (plain
  decoding 19.09 → 18.86 ms a token, drafted 12.19 → 11.88, same bits); one alone, the
  router, and prefill's tiled controllers got slower on BF16 and keep F32. Prefill's controllers on WMMA were rejected:
  their products are 16 us of a 458 us call.
  [Notes](2026-12-06-audit.md#finding-2-inklings-loop-controllers-as-bf16-where-three-share-a-launch).
- **Qwen4: 150 launches fewer a token** (921 → 771): the DeltaNet's two l2 norms in one,
  its gates in the delta rule's kernel, the heads' norm with the output gate; attention's
  norms, turns and cache stores in one (`rf_qwen4_attention_prep`) and its gate in its last
  kernel. The same bits; plain decoding 16.73 → 16.38 ms a token, drafted 13.18 → 12.97.
  The MoE block in one launch was measured in two pieces and rejected (0.4% for one, the
  other slower: every workgroup counting itself in costs more than a launch).
  [Notes](2026-12-06-audit.md#finding-2-qwen4s-launches-921-a-token).
- **Qwen4 prefill: the mixers' down product in fewer parts.** Cut into 16 parts for any pass
  it wrote 34 MB of partial sums at 2048 tokens; now 16 parts up to 512 tokens, 8 up to 1024,
  4 beyond, and waves past the product's 260 rows skip their work. 7896 tokens 5.04 → 4.81 s
  (1640 tok/s). [Entry](2026-12-06-audit.md#finding-3-qwen4s-prefill-kernel-by-kernel).
- **Qwen4 prefill: the heads' norms a wave a row.** 65536 rows of 128 were as many
  workgroups, 1 ms of starting them; 8 rows a workgroup with the same bits: ~310 us a call,
  7896 tokens 4.63 → 4.51 s (1752 tok/s).
- **Qwen4 prefill: the mixer moves 256 MB less a pass.** The norm is stored as f16 only (no
  float copy, no `to_f16`), and the up product mixes in its own launch on the matrix
  instructions, so the gates are never stored (`rf_qwen4_hc_up_gemm`). The same bits. A
  mixer 4.0 → 3.0 ms a pass of 2048 tokens; 7896 tokens 4.51 → 4.18 s (1891 tok/s).
- **Qwen4 prefill: the DeltaNet's convolution in chunks of 64 tokens side by side** (it
  went through a pass in order on 32 workgroups): 675 → 419 us a call, 4.18 → 4.15 s.
  The delta rule (341 ms) is bound by its arithmetic: without barriers (a wave a column
  group, built and measured) and with cached inputs it took the same time. A chunked form
  is not built ([why](2026-12-06-audit.md#rejected-the-delta-rule-without-barriers-or-in-chunks)).
- **Qwen4: a pass's scratch 1545 → 811 MiB.** The DeltaNet's, attention's, the experts' and
  the PLE's own buffers share one region: each is written and read within its block.
- **Inkling `--draft`: a prefill pass's features into the drafter in one call**, with one
  wait (it waited every 8 tokens): 7998 tokens 5.040 → 5.014 s.
- **A loaded model is in memory once**: `hipMemcpy` from the mapped file pinned it for the
  life of the process, and the kernel could not take the pages back. The upload goes through
  pinned memory of its own now and lets go of the file: resident 20.8 GiB → 309 MiB (Qwen4),
  16.8 → 0.3 (Inkling); loading 0.7 → 1.5 s
  ([notes](2026-12-06-audit.md#finding-4-a-loaded-model-was-in-memory-twice)).
- **Server: a reply cut short for want of memory is tested** (`RIFOSH_FAIL_BUFFER`,
  `test_out_of_memory`; since 2026-12-11 the toy family's `TOY_FAIL_BUFFER`). Writes queued for each connection are not built: the kernel takes
  2.7 MB for a client that reads nothing, 13000 tokens of a stream
  ([why](2026-12-06-audit.md#finding-4-a-client-that-stops-reading)).
- **One loader for the three kinds of file** (`rf_loader.h`): the checks of keys and tensors
  and the device copy were there three times. `struct rf_weight` has a header of its own, and
  Qwen4's files no longer include Inkling's model; `test_loader` tests the copy on a file made
  in the test ([notes](2026-12-06-audit.md#finding-5-one-loader-for-the-three-kinds-of-file)).
- **The chat templates' four common helpers are in `rf_chat_internal.h`**; their UTF-8 was
  shared already.
- **The kernels' smallest device functions are in `src/kernels/device.h`** (wave sum and max,
  sigmoid, halves, the order key): they were in up to three files each. Every kernel's code
  is what it was, by `tools/kernel_code.sh`, which hashes each kernel of the linked objects.
  Three `_tokens` exports that only a test called are gone; the other test-only exports are
  what fused kernels are tested against
  ([notes](2026-12-06-audit.md#finding-5-the-kernels-small-device-functions)).
- **Only Inkling's files include Inkling's headers.** `rf_ops.h` keeps the ten launchers every
  model uses; the rest is `rf_inkling_ops.h`. `main.c` reads its limits from `rf_engine.h`
  ([notes](2026-12-06-audit.md#finding-5-what-still-tied-the-rest-to-inkling)).
- **The code's shape is checked** ([notes](2026-12-07-checks.md)): `tools/layers.py` (which
  module of `src/` may include which, no cycles) and `tools/exports.py` (an export of `src/`
  that only tests or its own file use needs a reason). The first found Qwen4's kernels
  including Inkling's headers: `kernels/inkling_common.h` has Inkling's part of
  `ops_common.h`, every kernel's code the same. The second made three exports file-local
  and moved the golden dumps' reader to `tests/`.
- **Property tests and mutation testing** ([notes](2026-12-07-checks.md)): `RF_PROPERTY` in
  the harness, with round trips and models for the cursor, JSON, HTTP heads, the tokenizer
  and the byte-level table; `tools/mutate.py` mutates host C by its syntax tree and runs each
  file's tests. 3217 mutants of 12 modules: 711 survived before, 538 now, held as a baseline
  by the full gate (`tests/surviving_mutants.txt`, 535 not yet triaged).
- **One speculative loop; Inkling drafts while sampling**: the loop was there twice, and
  Inkling's took no sampler. It is once now, over four functions of a model, tested without
  one; an Inkling server drafts sampled requests too, 1.02x (prose) to 1.44x (edits) the
  plain speed with the same text. [Notes](2026-12-06-audit.md#findings-1-and-5-one-speculative-loop-and-inkling-drafts-while-sampling).
- **A drafted round, part by part** (the audit's finding 1): the tokens that wait go through
  the drafter with the first draft, the drafter's pick is 12 us instead of 91, and a batch's
  post and norm are one launch: 13.39 → 13.17 ms a token drafted, prefill 1% faster. Grouping
  a batch's picks by expert, the fused mixer for batches and the embedding table on the
  device were measured and rejected. [Notes](2026-12-06-audit.md#finding-1-a-drafted-round-part-by-part).
- **Qwen4 drafts while sampling**: the server used the drafter for greedy requests only, and
  the model's own defaults sample (temperature 1, top-k 20, top-p 0.95). Now the sampler picks
  each token from a round's rows and a draft is kept where it is the pick: the same tokens as
  plain sampling by seed, 55-57 -> 64-75 tok/s (1.11-1.37x over 8 runs, 65-81% of drafts kept).
  [Notes](2026-12-05-qwen4.md).
- **Qwen4: prefill passes of 2048 tokens** (were 512): 2631 tokens 1403 -> 1618 tok/s, 7896
  tokens 1347 -> 1534; decode the same. The scratch 0.4 -> 1.7 GiB. Tried and reverted: the
  per-layer embeddings gathered before layer 0 (no gain for decode, prefill 1.5% slower).
  [Notes](2026-12-05-qwen4.md).
- **The gate finds Qwen4's models**: `tools/check.sh` set only Inkling's four variables from
  their default paths, so Qwen4's seven model tests reported "Not Run" unless five variables
  were exported by hand. It sets all nine now and names the ones still unset in its summary.
  `tools/check.sh quick` with none set: the seven run and pass.
- **The architecture review's bugs** (its section 4): Inkling's token embedding stays in the
  file (248.5 MiB less on the device, measured) and the drafter's BF16 `markov_w2` is on the
  device only while it is quantized; the engine's reset takes Inkling's drafter back too; a
  chat's text is never parsed for control tokens (`a<|end_message|>b` in a message was 18
  prompt tokens against `a b`'s 17, now 24); Qwen4's rewind cannot move forward; types are
  checked before the copy; a prefill of nothing is refused. Three claims did not hold. The
  kernels' code is the same (269 hashes). [Notes](2026-12-11-review-bugs.md).
- **The server under clients and memory that misbehave**: a request sent on a waiting
  connection during another's long reply is answered, not dropped; SIGTERM stops a server
  whose client does not read (0.2 s, not never); text cut short for want of memory is a 500 or
  an error event, not a shorter reply; a 30 MiB request's buffer is freed; the tokenizer asks
  a quarter of the memory for a long word; Qwen4's device copy keeps the file's alignment
  whatever the host tables' sizes. Not done: a client that stops reading still holds the
  others up to 120 s. [Notes](2026-12-05-server.md).
- **Failures that passed for something else**: a failed Qwen4 call costs its sequence until a
  reset, not every slot until a restart; a stream whose pass failed ends with an error, not
  `finish_reason: "stop"`; a tool call there is no memory for fails the reply, where it was a
  null the server read. Each from a test that failed first.
  [Notes](2026-12-05-server.md).
- **Several cached conversations**: `serve --slots N` (default 4) keeps N Qwen4 sequences
  (~2.2 GiB each at 65K): a turn goes on from its own conversation's cache whatever ran in
  between, and a new conversation starts from another's tools (botface: 3,468 tokens).
- **Sampled decode**: the drafter catches up when it drafts or its rows fill, not every token,
  and top-k sampling finds its candidates in one pass (0.85 → ~0.2 ms a token): Qwen4 at 29.2K
  tokens, sampled, 46.1 → 49.4 tok/s.
- **Qwen4: a snapshot at the reply header** in the server: a regenerated or edited reply, or
  the same prompt again, goes back to it instead of prefilling everything (29.2K tokens: 4
  tokens, not 25 s).
- **Qwen4: decode attention in spans**: at 25.5K positions 85.7 → 19.8 ms a token (11.7 → 50
  tok/s), short prompts 18.3 → 17.5 ms: workgroups per span and kv head reading only QSA's
  picks, merged in order (a batch keeps single tokens' bits).
- **Qwen4: the DFlash2 drafter** (2026-12-10): `--draft Qwen4-35B-A3B-DFlash2-BF16.gguf`, a
  5-layer drafter that drafts 7 tokens in one pass, the same tokens as plain greedy. Code
  61.5 → 122.0 tok/s (the MTP head 96.6), a list 104.4 (87.8), prose 75.6 (71.5). Teacher-forced
  it matches llama.cpp's to 1e-4 (most tensors 1e-7). A round on code is 42 ms: the block 7.1,
  the model's batch ~34. [Notes](2026-12-10-dflash2.md).
- **Qwen4, 9/9: the MTP drafter**: `--draft mtp-Qwen4-35B-A3B-Q4_K_M.gguf` for generate and
  serve, the same tokens as plain greedy; 55 → 84 tok/s on code, 59 on prose (llama.cpp's
  draft-mtp 75 and 51, the same acceptance). The drafter matches llama.cpp's to 2e-7
  teacher-forced; the recurrent states rewind through rings of 9 slots.
  [Notes](2026-12-05-qwen4.md).
- **Qwen4, 7/9: prefill attention on the matrix instructions**: ~1020 → 1323 tok/s (2108
  tokens); head dim 256 as a pair of waves a head, each half of Q and O, scores exchanged
  through LDS; QSA's picks, unseen tiles skipped.
- **Qwen4, 7/9: the router tiled, the delta rule's inputs ahead**: ~1420 tok/s at 2-2.6K
  tokens, 1280 at 17.6K.
- **Qwen4, 7/9: QSA's indexer for a pass at once** on the matrix instructions: a 17,622-token
  prompt 838 → 1194 tok/s.
- **Qwen4, 7/9: prompt on the matrix instructions**: 281 → ~1020 tok/s (2108 tokens): dense,
  BF16 (k split for few rows) and expert GEMMs as Inkling's (SwiGLU gate+up, Q4_K/Q6_K down),
  the delta rule's state in registers for long passes. KL 0.006 against batches of 8 on the
  2631-token QSA prompt, the same next token.
- **Qwen4, 7/9: prefill passes**: prompts 512 tokens a pass (tiles of 8 where a kernel needs
  them), the bits of batches of 8: 211 → 281 tok/s.
- **Qwen4, 7/9: fewer launches**: 17.9 → 16.5 ms a token (60.5 tok/s), prompt 199 → 206
  tok/s: the mixer in 3 launches (one token), the MoE block in 5.
- **Qwen4, 7/9: speed, first step**: decode 20.2 → 17.9 ms a token (56 tok/s): the router's
  top-8 as workgroup argmaxes, few-row BF16 and F32 products a workgroup a row; GPU tests for
  Qwen4's kernels.
- **Qwen4, 8/9: serving** (before 7): `rifosh serve` runs Qwen4; rf_engine between the server
  and the two forward passes; Qwen4's chat template by hand, byte for byte on 54 jinja2 cases;
  its output parsed to reasoning, content and tool calls typed by the tools' schemas.
- **Qwen4, 6/9: QSA**: the sparse attention past 2048 positions (pooled f16 indexer keys,
  lightning-indexer scores, top 512 blocks by radix select); on llama.cpp's inputs every op
  within 1e-6, the picks the same but for ties. Found: this model's numbers are chaotic over
  long runs, llama.cpp 11-14% apart from itself across ubatch sizes.
- **Qwen4, 5/9: batches**: up to 8 tokens a pass, each the bits of single tokens (tested bit
  for bit on logits); prompts 54 -> 195 tok/s, decode unchanged.
- **Qwen4, 4/9: one-token forward pass**: every op within 8e-5 of llama.cpp teacher-forced,
  the same greedy tokens free-running; `rifosh generate` runs Qwen4 at 50 tok/s with
  correctness-first kernels.
- **Qwen4, 2-3/9: golden dumps and loader**: 16795 tensors of llama.cpp master's CPU pass;
  `rf_qwen4_load` puts 21.6 GiB on the device and keeps the 14 GiB PLE table and the token
  embeddings in the mapping; BF16 in rf_quant. The embedding and PLE gathers equal llama.cpp's.
- **Qwen4, 1/9: tokenizer**: the `qwen4` pre-tokenizer (llama.cpp's hand-written Qwen3.5
  splitter, ported), every id of 125 texts as llama.cpp master gives them. Reference: a
  llama.cpp master worktree, as the inkling2 checkout cannot load Qwen4.
  [Plan](2026-12-05-qwen4.md).
- **Server, 5/5: `rifosh serve`**: the OpenAI API (chat completions with tools and
  reasoning, completions, models; streamed or not) over HTTP, in C with no new dependencies.
  Greedy requests use the drafter; a request that continues the cached conversation reuses it
  (exact: a run stopped and continued gives one run's tokens). Checked with the `openai`
  client and by `test_server`. [Plan](2026-12-05-server.md).
- **Server, 4/5: chat format** (`rf_chat`): Inkling's Jinja template written out in C, the
  same bytes as jinja2 renders the GGUF's template in all 31 fixture cases (8 of them refusals);
  a token-level parser of the output into reasoning, content and tool calls; stop strings;
  tests and a fuzzer. [Plan](2026-12-05-server.md).
- **Server, 3/5: sampling** (`rf_sample`): penalties, top-k, top-p, min-p, temperature in
  llama.cpp's order, exact without sorting the vocabulary; draw for draw the same as a
  full-sort reference. 0.7 ms a token at 200K tokens with top-k, 1.5 ms without.
  [Plan](2026-12-05-server.md).
- **Server, 2/5: HTTP** (`rf_http`): a request-head parser over a buffer (Content-Length
  bodies only), response and SSE writers; tests and a fuzzer (39M runs clean).
  [Plan](2026-12-05-server.md).
- **Server, 1/5: JSON** (`rf_json`, `rf_buf`): a strict parser and a writer that spells
  values as Python's json.dumps does (the chat templates' tojson); tests against its output, a
  fuzzer (11M runs clean). [Plan](2026-12-05-server.md).
- **Cleanup: ops.hip split** into ops, mix, control and attention files with a shared header;
  every kernel's ISA identical. [Entry](2026-12-05-cleanup.md).
- **Cleanup: rf_forward.c tidied** (shared builders for the router and attention-prep
  arguments, the old-key selection and tier layout as functions) and dead code looked for;
  same bits and speed. [Entry](2026-12-05-cleanup.md).
- **Decode: the convolution in the mix after it**: for one token, the post-attention and
  post-FFN convolution-and-add runs inside the next single-column mix, with the same bits.
  580 -> 512 launches a token; 20.5 -> 19.9 ms a token at position 2000.
  [Entry](2026-12-04-launch-fusion.md#the-convolution-in-the-mix-after-it-2026-12-05).
- **A core visit's Q, K and V controllers in one launch** (`rf_loop_controllers`), same bits:
  512 -> 464 launches a token, 19.9 -> 19.75 ms a token; batches ~0.4-0.5 ms less (n = 7
  49.56 -> 49.07). [Entry](2026-12-04-launch-fusion.md#a-core-visits-three-controllers-in-one-launch-2026-12-05).
- **Prefill: the norms write the f16 inputs** the GEMMs take, in place of a conversion
  after each (15 -> 0.2 ms a 2048-token prefill). Same logits; 1723 -> 1735 tok/s.
  [Entry](2026-12-04-prefill.md#the-norms-write-the-f16-inputs-2026-12-05).
- **Drafter attention once per KV head**: a block of 7 drafts at 128K, 35.1 → 14.0 ms
  (1K: 9.9 → 8.9). [Entry](2026-12-04-long-context-attention.md#the-drafter-past-16k-keys).
  [Entry](2026-12-04-two-tier-kv.md).
- **Two-tier scan by table lookup**: per token and query head, q's part for each 4-bit pair
  of codes in LDS; a key's score is 64 lookups a head. 147 -> 108 us a call at 64K, top 1024
  24.11 -> 23.80 ms a token. [Entry](2026-12-04-two-tier-kv.md#the-scan-by-table-lookup-2026-12-05).
- **Two-tier: the old keys on their own**: a kernel that lists the keys some query takes
  (2048 a workgroup) and reads only those, in place of 257 chunk workgroups a head at 64K.
  The global visit's attention 246 -> 112 us; top 1024 23.32 -> 22.45 ms a token at 64K, 25.59 -> 24.18 at 128K.
  Batches keep each token's bits. [Entry](2026-12-04-two-tier-kv.md#the-old-keys-on-their-own-2026-12-05).
- **Two-tier from the CLI**: `rifosh generate --tier-top K [--tier-tail]`, prompts up to 1M
  tokens, `rifosh tokenize`; prefill attends exactly with the tier on (575 -> 1390 tok/s on
  37K tokens). On a code text top 1024 + tail agrees with exact on every top-1 at 32K and
  128K. [Entry](2026-12-04-two-tier-kv.md#a-second-text-the-cli-and-prefill-2026-12-05).

- **The architecture rework's phase 0: seams and tools.** The engine takes its families, and
  it and the server are host-only code (`rifosh_core`). A toy family (`tests/toy/`) stands in
  for a model: the engine's and the server's tests run on it in every preset, 17 s, with
  exact answers; `fuzz_serve` fuzzes whole requests; both files are in `tools/mutate.py`. A
  family suite (`tests/family_suite.c`) is what the engine asks of a family, and the toy,
  Inkling and Qwen4 (both drafters) pass it. `rf_server.c`'s mutants: 508 of 570 killed. The
  tests found two wrong answers of the server's, fixed: a drafted reply that ends on its last allowed token said `length`, and a
  body over 32 MiB got 431. New tools: `tools/launchers.py` (every launcher has a GPU test,
  in the gate), `tools/alternate.py` (two builds' benchmark in turns),
  `tools/budget.py` (a kernel trace to the budget's table), and the list of kernels the
  system's compiler spills (`tests/system_compiler_spills.txt`). No kernel changed, by hash.
  [Entry](2026-12-11-phase0-seams.md).

- **The review's last three fixes have their tests**: model files wrong in one tensor's
  type, made from the real file's head over a hole (`test_wrong_model`), and the loaders
  with a `calloc` that fails (`test_load_fails`).
  [Entry](2026-12-11-review-bugs.md#later-the-three-fixes-without-a-test-2026-12-11).
- **Phase 1, step 1: the shared kernels know no model.** Qwen4's three kernels left
  `gemm.hip` and `moe_q4_k.hip`, the matrix instruction's blocks got a header, and
  `tools/layers.py` lets shared kernels include only shared code. No kernel's code changed.
  [Entry](2026-12-11-phase1-boundaries.md).
- **Phase 1, step 2: the plain operations are shared.** `ops.hip` is a shared file
  (Inkling's part is `inkling_ops.hip`), and two kernels that were there twice are there
  once: `rf_silu_mul` for both models, BF16 rounding in `rf_round_input`.
  [Entry](2026-12-11-phase1-boundaries.md#2-the-plain-operations-are-shared-and-two-duplicates-go).
- **Phase 1, step 3: shared launchers in shared files.** `rf_moe_group` and the Q8_0 dense
  product left the models' kernel files and headers.
  [Entry](2026-12-11-phase1-boundaries.md#3-a-shared-launcher-is-declared-and-built-in-shared-files).
- **Phase 1, step 4: Inkling's files carry its name** (`rf_inkling_*`, `kernels/inkling_*`),
  as Qwen4's do. `tools/layers.py` has a pattern where it had 16 names.
  [Entry](2026-12-11-phase1-boundaries.md#4-inklings-files-carry-its-name).
- **Phase 1, step 5: Inkling's types, functions and constants carry its name**
  (`rf_inkling_model`, `rf_inkling_forward`, `rf_inkling_draft`, `RF_INKLING_HIDDEN` and 54
  more). Phase 1 is done: 266 kernels, none with other code than before it but for one
  kernel deleted and two offsets.
  [Entry](2026-12-11-phase1-boundaries.md#5-inklings-types-functions-and-constants-carry-its-name).
- **Phase 2, part A: the shared device code is in `kernels/prim/`** (`math`, `reduce`,
  `norm`, `quant_blocks`, `wmma_blocks`), from six places. 266 kernels, each with the hash
  it had. [Entry](2026-12-11-phase2-prim.md).
- **Phase 2, part B, the first ports**: Qwen4's expert products with their rows' length
  fixed, 4278 -> 4213 us a token (+1.5%, `bench_qwen4` against `main` in turns), and one
  conversion to f16 for both models. An audit found flat loads in 15 kernels of 266, none
  where the review looked. [Entry](2026-12-11-phase2-ports.md).
- **Phase 2, round 2**: Qwen4's dense Q4_K rows with their 8 blocks fixed, +9.2% on
  `bench_qwen4`'s new `dense_q4_k` (2174 -> 1974 us a token), +11.4% for 4 tokens. The router's
  selects and the pair sums measured at nothing and were reverted.
  [Entry](2026-12-11-phase2-ports.md#4-qwen4s-dense-q4_k-rows-8-blocks-at-compile-time-round-2).
- **Phase 3, the host building blocks**: `rf_carver.h` (Inkling's pass and the DSpark drafter
  one allocation each), `rf_linear` (both models' Q4_K and Q6_K products), `rf_hip_latch`,
  `rf_dequantize_row`, `rf_loader_device_copy`. No kernel changed; both models' golden tests
  pass. [Entry](2026-12-11-phase3-host-blocks.md).
- **Phase 4, the whole contract**: pre-tokenizers and chat formats are tables; the server's
  snapshot points come from the chat render; Inkling keeps sequences and snapshots (3636 MiB a
  slot at 65536 tokens with the drafter), its drafter follows every call, and the engine runs
  the speculation loop over a family's calls. `bench_engine` times any family. The run-time
  shapes (`rf_hparams`) wait for a second checkpoint size. [Entry](2026-12-11-phase4-contract.md).
- **The server's backlog, looked into**: a client that leaves a non-streamed reply is not
  noticed (the reply runs on), `/health` waits behind any reply, a 32 MiB word could be refused
  by its size before 11-15 s of tokenizing, and `logprobs` is ignored, not refused. All five
  fixes built the same day: a client gone at 0.5 s now stops its reply at 0.55 s (was 6.05),
  `/health` during a reply is answered in 0.06 s (was 2.74). [Entry](2026-12-11-server-backlog.md).
- The architecture review's leftovers: Inkling's failed pass refuses its sequence until a reset,
  and the model suites fail a real pass (a wrapped `hipStreamSynchronize`); the last drafted
  round drafts no row it does not read, so drafting fills the context as plain decoding does;
  the loader's refusal is shown to come before the copy; Inkling's 47 launcher names carry its
  name, and `tools/kernel_code.sh` hashes a distance to a table as what it reaches (277
  kernels the same). The budget is one table a model, from `tools/budget.py`. Qwen4's mixer
  output as f16 once a layer: no change (2104.5, 2091.0 -> 2090.2, 2102.0 prefill tok/s),
  reverted. [Entry](2026-12-11-architecture-leftovers.md).
- **Serve by name**: `rifosh serve qwen4` takes the model, its drafter and any settings from
  `~/.config/rifosh/models.conf` (`rf_config`, fuzzed); flags win over them, and `rifosh models`
  lists them. `serve`'s defaults are now a coding agent's: 131072 tokens, 2 slots (~30 GiB with
  either model). On code Qwen4 drafts fastest with DFlash2: 92-103 tok/s, MTP 82-87, none 60.
  [Entry](2026-12-11-serve-by-name.md).
- **Several models, one server**: `rifosh serve qwen4 inkling` (or `rifosh serve`, the whole
  file) serves both; a request's `model` picks one, and one not served is a 404 (it was not
  read). Each loads at its first request and stays; a model that cannot load unloads the one
  used longest ago. Both together take 63.4 GiB; Inkling loads in 1.9 s from the page cache,
  6.9 s from disk, and switching between loaded models costs nothing.
  [Entry](2026-12-11-serve-several.md).
- **Inkling's drafter at every length of a long context**: a reply failed ("the forward pass
  failed", from pi) when it reached token 39681 of a 131072-token context. The drafter's
  attention splits its keys into up to 32 slices, and its scratch was sized for the slices of
  the whole context, 31, though 27% of the shorter lengths take 32. Sized for the most now;
  no kernel changed. [Entry](2026-12-11-draft-partials.md).
- **Qwen4's drafter is the MTP head again, Qwen's of 2026-12-07**: on eight of a coding
  agent's requests (sampled at temperature 1, thinking on, 4K-43K tokens) it gives 77 tok/s,
  the old head 69, DFlash2 60, none 57; DFlash2 loses on short turns. Greedy on code DFlash2
  still wins (115 against 103). DFlash2's layers as Q4_K: as many drafts kept, ~9% faster.
  The head's 3 drafts and 0.5 cut stay. [Entry](2026-12-12-qwen4-drafters.md).
- **Two explainers**: `docs/architecture.md` (the theory of an inference engine, and rifosh's
  code around it) and `docs/hip.md` (HIP, with rifosh's kernels as the examples), with Mermaid
  diagrams and four SVG figures; the README links both. [Entry](2026-12-12-explainers.md).
- **The gate stops when only docs changed**: `tools/check.sh` (quick and commit) exits at once
  when every uncommitted change is to docs/, notes/, a top-level `*.md` or LICENSE.
  [Entry](2026-12-12-gate-docs-only.md).
- **The server refuses web pages** (a request with an `Origin`, 403) unless `--cors` names
  theirs; between a reply's tokens it waits for no client (one that read nothing stopped a
  reply 30 s and more); it answers `Expect: 100-continue` (curl's bodies past 1 MiB waited
  1.01 s, now 0.055). [Entry](2026-12-12-serve-hardening.md).
- **NemoChonk Nano begun** (branch `nemochonk`): in llama.cpp on the box it decodes at 34.7
  tok/s on Vulkan (26.9 on HIP), prompts at 670 (320); its GGUF's chat template is a stub
  that drops tools. A golden dump; MXFP4 in `rf_quant`, checked against gguf-py; Tekken's
  `tekken-num3` pre-tokenizer, 131 texts with llama.cpp's ids.
  [Entry](2026-12-18-nemochonk-start.md).
- **Every build on ROCm's clang 24** (ROCm 10.2 came on 2026-12-17; the system clang 23 can
  no longer link its device libraries): `asan`, `tidy` and `coverage` too, as ROCm's clang 22
  odr-violation under ASan is gone. Device code generated by file (`-fno-offload-lto`): the
  default LTO put 40 kernels in scratch. The Q4_K segments' per-T plans scanned again, T = 6..8
  up to 37% faster than clang 22's plans under clang 24; `bench/baseline.json` written again
  (prefill parts 9-19% faster from the compiler). The system clang's spill list is gone.
  [Entry](2026-12-18-clang24.md).
- **MXFP4 expert kernels** (branch `nemochonk`): four MXFP4 blocks are a Q8_0 pair's 68
  bytes, so MXFP4 takes the pairs' decode kernels (an output per expert, and the router's
  sum); its codes decoded by byte permutes, 75 -> 203 GB/s. `bench_nemochonk`: up 188, down
  with the sum 167 GB/s over 28 layers, 5.3 ms a token. Inkling's and Qwen4's kernels
  unchanged. [Entry](2026-12-18-nemochonk-mxfp4.md).
- **NemoChonk's forward pass, a token at a time** (branch `nemochonk`): the loader (the two
  files merged into one), its kernels (the wide residual, GDP, MQA, the router), and a pass
  that gives llama.cpp's greedy tokens on the golden dump; each op on llama.cpp's inputs
  within float rounding, all 2520 expert choices the same. Not tuned: 31.2 tok/s decode
  (llama.cpp 34.7 on Vulkan). Q8_0 and Q8_K rounding of a block of subnormals gave NaN; now
  zeros, as ggml. [Entry](2026-12-18-nemochonk-forward.md).
- **NemoChonk's prefill on the matrix instructions** (branch `nemochonk`): passes of several
  tokens, then for more than 8 the Q8_0 products on a new Q8_0 GEMM, the experts on an MXFP4
  expert GEMM (the sort up to 512 experts) and the router on Qwen4's F32 router GEMM, now
  shared. A 512-token prefill 112 -> 958 tok/s (llama.cpp 670 on Vulkan), 2048 894, 4096
  751; batches of 8 unchanged at 11.4 ms a token. Such a prefill is within KL 1e-7 of
  batches, not their bits. [Entry](2026-12-18-nemochonk-prefill.md).
- **NemoChonk end to end** (branch `nemochonk`): behind the engine, so `rifosh generate` and
  `rifosh serve` run it; its chat format from llama.cpp's template (tools, thinking; 67
  jinja2 fixtures matched), two snapshots of its states, one sequence, no drafter. The family
  suite takes a family without a drafter, and passes for it; the server test runs it. Decode
  31 tok/s, 15.7 at a 9000-token context (attention: next). [Entry](2026-12-18-nemochonk-engine.md).
- **NemoChonk's attention at long context** (branch `nemochonk`): decode split over
  positions (a token's split by its own length, so batches keep their bits), prefill on the
  matrix instructions. Decode 30.2 tok/s at 16384 (11.4 before), prefill 807 tok/s there
  (334); over the server, a 9033-token prompt 845 tok/s and 29.5 tok/s after it. Scratch 34
  MB where it was 4 GiB at 131072. [Entry](2026-12-18-nemochonk-attention.md).
- **NemoChonk's decode, fewer launches** (branch `nemochonk`): the streams' read and its
  norm in one kernel, several Q8_0 products of one input in one launch
  (`rf_matvec_q8_0_segments`, each row the bits it gets alone). 1037 launches a token to
  732; decode 31.4-31.8 ms to 29.8 (33.5 tok/s), batches of 8 11.3 to 10.2 ms a token.
  [Entry](2026-12-18-nemochonk-launches.md).
- **NemoChonk's MTP drafter** (branch `nemochonk`): its head exported from Mistral's
  safetensors by range requests (1.8 GB of 190) and llama.cpp's converter; loaded beside the
  model, drafting from the output's first 32768 rows; GDP's states in a ring of 9 slots so a
  pass can be taken back. Decode greedy 33.6 tok/s plain, with the drafter 52.2 on code, 49.5
  on prose, 42.6 on a chat story (3 drafts, p_min 0.5), the same text; llama.cpp gains 2-11%
  from it. Against a dump of llama.cpp's drafter, teacher-forced, the same drafts.
  [Entry](2026-12-18-nemochonk-drafter.md).
- **NemoChonk's batches read each expert once** (branch `nemochonk`): a drafted round is the
  model's batch (~1.5 ms a draft step besides), and each token in a batch read its own 10
  experts a layer; 4 consecutive tokens pick 28.5 distinct, not 40. Picks grouped by expert
  (`rf_moe_matvec_mxfp4_grouped`, each token's bits): a batch of 4 47.3 to 41.8 ms, drafted
  decode 52.2 to 55.3 tok/s on code, 49.5 to 52.6 on prose, 42.6 to 44.4 on a chat story,
  the same text. [Entry](2026-12-18-nemochonk-batch-experts.md).
- **NemoChonk's expert kernels faster** (branch `nemochonk`): the MXFP4 down gave each lane of
  a wave its own 512 bytes of f32 input; a unit of neighbouring rows to neighbouring lanes
  shares them, the same bits: down + sum 167.7 to 200 GB/s, a grouped batch of 4 164.7 to 189.7,
  the up 188 to 195.5 (a tile without a second round). Inkling's kernels unchanged. Decode
  29.8 to 29.1-29.5 ms a token (34.3 tok/s), drafted 57.5-57.9 on code, 54.6-54.9 on prose,
  46.0 on a chat story. [Entry](2026-12-18-nemochonk-expert-kernels.md).
- **A faster sampler, and the context's tokens among NemoChonk's drafts** (branch
  `nemochonk`): a draw over 262144 tokens took 1.22 ms, 0.94 of it libm's `exp`; an `exp` of
  the sampler's own in loops that vectorize, and no gather without filters: 0.16 ms. Sampled
  decode through the server 32.8 to 34.1 tok/s plain, 50.0 to 55.4 drafted on code at
  temperature 0.7. The drafter also picks from the output rows of the context's tokens past
  its 32768 (up to 8192, copied as they come): greedy drafted 57.9 to 62.1 tok/s on code,
  54.9 to 58.3 on prose, chat 46.0 to 45.3; the same text.
  [Entry](2026-12-18-sampler-and-drafts.md).
- **Responsive long prefills and multiple NemoChonk sequences**: `rf_server` runs long prefills
  in chunks of 2048 tokens (`PREFILL_STEP`), answering `GET`s, emitting `: prefill done/total`
  SSE progress comments on streams, and cancelling promptly when the client disconnects or
  SIGTERM arrives (preserving the partial prefix in the cache). NemoChonk's forward pass now
  supports multiple sequences (`--slots`, `use`, `clone`), keeping per-sequence KV caches, GDP
  rings, snapshots and drafter state apart from the shared scratch.
  [Entry](2026-12-19-prefill-cancel-and-nemochonk-slots.md).
- **Streamed tool-call deltas**: `rf_chat_stream` (`stream_calls = true`) and `rf_server` now
  emit `delta.tool_calls` incrementally as tokens arrive across all three chat formats
  (NemoChonk, Qwen4 string parameters, Inkling) instead of buffering a whole tool call until
  its closing tag, preventing client idle timeouts on large file edits and showing live
  progress. [Entry](2026-12-20-stream-tool-calls.md).
- **Vision planned, and measured in llama.cpp**: the three projectors read (NemoChonk's 3.14
  GiB, Inkling's 0.60, Qwen4's 0.84), llama.cpp's encode timed on the box: 0.15 to 3.4 s an
  image, NemoChonk 3.0 s at 1540 px (2119 image tokens, then 6.3 s of prefill). Attention is
  38-72% of a large image's work. `rf_gemm_bf16` runs the encoders' linear layers at 16-19
  TFLOP/s (llama.cpp's whole encoder 10-15). llama.cpp decodes with Wuffs; stb differs on 1-6%
  of JPEG bytes, so Wuffs is vendored. Qwen4's PLE takes 248056 on image positions.
  [Plan](2026-12-20-vision-plan.md).
- **Vision Phases 0 and 1 (golden dumps and plumbing)**: `rf_golden_dump` dumps multimodal
  runs via `mtmd` (`rgb.bin`, `inp_raw`, ViT layers, `projected_embd`, prefill logits), with
  exact and resized NemoChonk Nano CPU dumps generated. Vendored Wuffs (`third_party/wuffs/`),
  added `rf_base64`, `rf_sha256`, `rf_image` (matching NemoChonk's `rgb.bin` bit-for-bit and
  `inp_raw` within `1e-6`), `fuzz_base64`/`fuzz_image`, `mmproj`/`--image`/`--image-max-tokens`/
  `--max-body` config and CLI, `rf_chat` image slots, `rf_engine` stepped encode and chunked
  prefill, and `rf_server` image validation, SHA-256 embedding/prefix caching, and `: encode`
  progress/cancel tested end-to-end on `toy_family`.
  [Entry](2026-12-20-vision-plumbing.md).
- **Vision Phase 2 (shared GPU encoder kernels)**: non-causal WMMA flash attention
  (`rf_vision_attention`, dims 64/80/128, V-swizzled LDS, 26.6–29.0 TFLOP/s, zero scratch),
  BF16 GEMM optional bias and f16 output, padded patch im2col, `pair_sum` RMSNorm and
  LayerNorm with f16 output, tanh/erf GELU, SwiGLU, layer scale and 2D RoPE (interleaved and
  non-interleaved), all tested against CPU references (`test_vision_ops`, `test_gemm`).
  `bench_vision` (`tools/bench.sh`, release, 2026-12-20): NemoChonk 8320 patches 2449 ms
  (llama.cpp 3013, 1.23×), Inkling 16061 patches 1546 ms (llama.cpp 3416, 2.21×), Qwen4 16060
  patches 2096 ms (llama.cpp 3370, 1.61×). [Entry](2026-12-20-vision-kernels.md).
- **Vision Phase 3 (NemoChonk Nano end-to-end)**: `rf_nemochonk_vision` loads the 3.14 GiB
  `pixtral` mmproj and runs the 30-layer ViT, 2×2 `F.unfold` merger (`rf_vision_merge_2x2_f16`),
  tanh-GELU projector and `[IMG_BREAK]` insertion with stepped per-layer progress/cancel;
  `rf_nemochonk_forward_embd` feeds embedding rows into the 3 residual streams and updates the
  MTP drafter in place; wired into `rf_engine_nemochonk`. Verified on `cpu-vision-exact` and
  `cpu-vision-resize` (teacher-forced `pre_ln` `6–7e-7`, worst layer `1.7–2.3e-3`, projector
  `1.8e-3` / cos `0.999998`; all 3 greedy tokens and MTP drafting match llama.cpp). End-to-end
  at 1540×1174 (cap 2116, release, 2026-12-20): 2.67 s encode + 2.39 s prefill = 5.06 s TTFT
  against llama.cpp's 9.33 s (1.84×). [Entry](2026-12-20-nemochonk-vision.md).
- **Vision Phase 4 (Inkling 2 Mini end-to-end)**: `rf_inkling_vision` loads the 0.60 GiB
  `inkling2v` mmproj (422 tensors) and runs the 23-layer ViT (CLS token, bilinear-interpolated
  32×32 positions, non-interleaved 2D RoPE `w/h`, LayerNorm + bias, layer scale, erf-GELU,
  2×2 spatial merge, 4096→4096→2304 erf-GELU projector) with stepped progress/cancel;
  `rf_inkling_forward_embd` bypasses `token_embd_norm`, `rf_inkling_spec_embd` injects DSpark
  target features over image rows, wired into `rf_engine_inkling`; all Phase 2 vision kernels
  are now live (removed from `tools/exports.py` `KEPT`). Verified on `cpu-vision-exact` and
  `cpu-vision-resize` (teacher-forced `patch` `2.1–2.4e-6`, `embeddings` `1.0–3.6e-9`, worst
  layer `0.9–1.2e-3`, `projected` `1.7e-3` / cos `0.999999`; LLM prefill KL `2.7–7.8e-4`, all 3
  greedy tokens and DSpark drafting match llama.cpp). End-to-end (`rifosh generate`, release,
  2026-12-20): 640×488 encode **73 ms** (vs 168 ms, 2.30×), 1540×1174 cap 1024 **291 ms** (vs
  454 ms, 1.56×), 3080×2349 cap 4096 **1831 ms** encode + 2513 ms prompt = **4.34 s TTFT** (vs
  7.57 s, 1.74×). [Entry](2026-12-20-inkling-vision.md).
- **Vision Phase 5 (Qwen4 35B-A3B end-to-end)**: extended `rf_gemm_bf16` to `k % 16 == 0`
  (`gemm_bf16_k16_kernel`, zero scratch), added `rf_vision_im2col_2x2_f16`,
  `rf_vision_qkv_rope_pad_f16`, `rf_vision_unpad_f16`, `rf_qwen4_mrope` (3D interleaved
  M-RoPE), and `rf_qwen4_vision` (0.84 GiB `qwen3vl_merger`, temporal-2 patch sum, 48×48
  align-corners bilinear pos embd, 27-layer ViT with `d_head = 72 → 80` pad, tanh-GELU FFN
  and 4608→4608→2048 projector, stepped cancellation); added `rf_qwen4_forward_embd` with
  decoupled `rope_pos`, QSA pooled-key 3D M-RoPE, PLE image token `248056`, and MTP / DFlash2
  catch-up; wired into `rf_engine_qwen4`. Verified in `test_qwen4_vision` on `cpu-vision-exact`
  and `cpu-vision-resize` (teacher-forced ViT `projected` `1.54–1.56e-3` / cos `0.999999`,
  LLM `ple_embd = 0`, `Qcur-3`/`Kcur-3` `1.1e-6`–`1.4e-4`, 3/3 greedy tokens, snapshot/restore
  and MTP). End-to-end (`rifosh generate`, release, 2026-12-20): 640×488 encode **91 ms** (vs
  148 ms, 1.63×), 1540×1174 cap 2116 **735 ms** encode + 867 ms prompt = **1.60 s TTFT** (vs
  2.31 s, 1.44×), 3080×2349 cap 4096 **2452 ms** encode + 2007 ms prompt = **4.46 s TTFT** (vs
  6.49 s, 1.45×). [Entry](2026-12-20-qwen4-vision.md).
- **Coding-agent serving improvements**:
  1. **Prefix cache**: Inkling reply-boundary snapshot before `<|end_message|>` (plus explicit
     `chat` flag in `save_points`), and cache-miss divergence logging with token id + escaped
     text snippets (`rf_chat_inkling.c`, `rf_server.c`).
  2. **Suffix-lookup + sampled drafting**: pure-C 65K-window 3-gram hash-chain suffix lookup
     (`rf_lookup.[ch]`) used both hybrid ahead of neural drafters and standalone via
     `--draft lookup` across all three families, plus rolling-acceptance adaptive draft length
     and zero-streak backoff for sampled decoding (`rf_spec.c`). Measured on Inkling 2 Mini
     (release, 2026-12-20): verbatim header edit **131.5 tok/s** with `--draft lookup` vs 50.7
     plain (**2.59×**); sampled code (`temp=1.0`) **93.8 tok/s** vs 52.5 plain (**1.79×**).
  3. **Constrained decoding**: pure-C JSON / JSON-Schema + `tool_choice` (`"required"` and
     named function) logit masker (`rf_chat_constraint.[ch]`) with pre-decoded `rf_vocab_index`,
     256-bit first-byte / string-safe / XML-safe fast paths, thinking-block wrappers, full tool
     `parameters` schema enforcement across Inkling, NemoChonk, and Qwen4 XML
     (`<parameter=NAME>...</parameter>`), and libFuzzer target `fuzz_constraint`
     (`test_constraint`, `test_server_toy`, `fuzz_corpus.constraint`).
     [Entry](2026-12-20-coding-agent-serving.md), [Qwen4 schemas & fuzzer](2026-12-20-constraint-qwen4-fuzz.md).
- **Fast content-addressed commit gate**: ELF64 semantic section hashing + 16-entry pass cache
  and per-family `test_server.<family>` `.o`-slice hashing (`tools/changed_tests.py`),
  header-aware incremental `tidy-hip` (`tools/tidy_hip.py`), split `test_server.{inkling,qwen4,
  nemochonk}` with family-clustered GPU `COST` scheduling, and fast-first CPU/GPU-overlapped
  `tools/check.sh` (warm no-op `3 s`, Inkling-chat edit selects `14/89` tests skipping all Qwen4
  and NemoChonk tests). [Entry](2026-12-20-fast-gate.md).
- **Shared-prefix base, multi-turn checkpoints, and grow-on-demand KV slots**: per-slot KV
  caches (and Inkling DSpark) start at 4096 tokens and double on demand up to `max_context`
  with proportional `[0..pos)` `clone`, 4 snapshots per sequence (`HEAD` + 3-turn rolling ring),
  a dedicated pinned shared-base sequence that survives full active-slot eviction, non-
  destructive cross-slot turn forking, and consistent leading-system `head_end` across Qwen4,
  Inkling, and NemoChonk (`18.7×–33.2×` faster shared-base TTFT after full slot eviction at
  131K/4 slots, release, 2026-12-20). [Entry](2026-12-20-shared-prefix-slots.md).
- **NemoChonk DSA (>2048) and MoE tail / router fusion**: full lightning-indexer DSA (`score`,
  signed IEEE-754 radix `select` top-2048, sparse f32 split-merge MQA) on trunk and MTP
  (`0/65536` top-k misses and `< 6e-6` rel err on exact llama.cpp inputs, `4/4` greedy tokens
  on 2282-token `cpu-dsa` dump, `1.64×` faster than dense MQA at 16K in `bench_nemochonk`);
  fused `rf_nemochonk_route`, `rf_nemochonk_q8_0_relu2`, `rf_nemochonk_moe_tail` (`183.6 GB/s`,
  `-145` launches/tok), and multi-token `rf_matvec_f32_tokens` (`3.3×` faster 4-token router),
  lifting NemoChonk plain decode from `30.57` to `33.84 tok/s` (`+10.7%`, release, 2026-12-20).
  [Entry](2026-12-20-nemochonk-dsa-moe.md).
- **Vision BF16 WMMA and non-finite guards**: added native RDNA3 BF16 WMMA (`x_bf16` in
  `rf_gemm_bf16`, `bf16` outputs on `rf_swiglu`/`rf_gelu_tanh`/`rf_gelu_erf`) for FFN `down`
  and MLP projector `mm_2` across all three vision encoders, fixing a Pixtral layer-29 FP16
  overflow (`> 65,504`, `max_abs = 3.77e5` on a `1280×720` screenshot) that produced `NaN`
  embeddings and infinite `<unk>` streaming; added fail-fast non-finite checks on vision
  embeddings (`rf_engine_encode_image`) and LLM logits (`rf_server.c`, `rf_spec.c`).
  [Entry](2026-12-21-vision-bf16-and-nan-guards.md).
- **Muse Glimmer 1.5 research, Strix Halo kernel experiments, and prerequisite refactorings**:
  benchmarked `gfx1151` microkernels for 30B dense `n_embd=6656` (`WMMA16` flat `81.0–81.8 ms`
  across `T=1..16` vs scalar matvec collapsing at `T=8`; branchless FP16 UE4M3 + joined
  half-wave `NVFP4` matching `Q4_K` at `185.6 GB/s` verify and `28.5–29.5 TFLOP/s` prefill;
  zero-scratch WMMA Shared-KV Split-K 16:1 GQA cutting 128K `T=8` from `163.8` to `13.44 ms`;
  5L 4-bit DFlash-2 with pruned 40K head at `8.07 ms`) and landed four model-agnostic
  prerequisites gated cleanly by `tools/check.sh commit` with identical existing kernel hashes:
  1. `RF_NVFP4 = 40` CPU reference codec (`rf_quant.[ch]`, `test_quant.c`).
  2. Wide `rf_rms_norm` for `n > 3072` (`ops.hip`, `test_ops.c`, zero scratch).
  3. `RF_SPEC_BATCH_MAX = 16` / `RF_ENGINE_DRAFT_MAX = 15`, decoupled MoE `sample_rows`, and
     dense `cheap_verify` policy (`rf_spec.[ch]`, `rf_engine_*.c`, `test_spec_run.c`).
  4. Shared `rf_dflash_walk.[ch]` (with optional `softcap`) and `kernels/dflash.hip`
     (`rf_top_k`, `rf_dflash_conv`, `test_dflash_walk.c`).
  [Plan & experiments](2026-12-22-muse-glimmer-plan.md).
- **Muse Glimmer 1.5 30B full support** (trunk + 5L DFlash-2 + ATEM chat/constraints + 50L
  ViT-G/14 vision): shared dense `NVFP4`/`WMMA16`/`WMMA48`/`SwiGLU` kernels (`gemm_dense.hip`,
  `220.6 GB/s` T=1 FFN, `1.22 ms` T=16 FFN, 0 scratch), zero-scratch WMMA Split-K 16:1 GQA
  (`0.095 ms` T=16 at 4K), 52-layer hybrid SWA/Global trunk (`KL = 8.68e-13` teacher-forced,
  `KL = 0.00276` past 2048 SWA eviction, `0/202048` WMMA16 `T=6` vs `T=1` bit diffs), 5-layer
  DFlash-2 with deferred injection and pruned 40K head (`13.78 tok/s` plain, **`63.22 tok/s`**
  on Python code at `6.38 tok/pass`, **`180.7 tok/s`** on `bench_engine` 512, **`490.4 tok/s`**
  prefill, release, 2026-12-22), byte-exact ATEM Jinja2 chat + XML tool parsing + JSON/ATEM
  logit constraints, and 50-layer ViT-G/14 sparse-window vision encoder (`0.420 s` for
  `640×488 → 374 tokens`, `KL = 0.0002634` vision+trunk).
  [Entry](2026-12-22-muse-glimmer.md).
- **OpenRouter-style `/v1/models` reasoning metadata & native video input (Qwen4 + Muse Glimmer
  1.5)**: added OpenRouter `ModelReasoning` (`default_effort`, `default_enabled`, `mandatory`,
  `supported_efforts`) and `video` modality announcement in `/v1/models`; implemented
  `ffprobe`/`ffmpeg` video frame extraction (`rf_video.{h,c}`), temporal Conv3d (`pt=2`) frame-pair
  encoding on Qwen4 (`rf_qwen4_vision_encode_pair`) and Muse Glimmer 1.5
  (`rf_muse_vision_encode_pair` + zero-scratch `rf_muse_pool_2x2` `2×2` video spatial pooling),
  OpenAI `video_url` / `input_video` data-URI support with multi-turn KV prefix reuse and deferred
  encoding in `rf_server.c`, and CLI `--video` in `rifosh generate` (`0.275 s` for 4-frame /
  2-pair 224×224 Muse video encode, verified live 2-turn red→blue video inference + 100% KV reuse
  on both Muse Glimmer 1.5 and Qwen4 35B-A3B, 2026-12-22).
  [Plan & audit](2026-12-22-video-support-plan.md).
- **Quick-wins hardening & doc sync**: fixed `draft = lookup` in `models.conf`, `rifosh models`,
  and multi-model `rifosh serve` (`src/main.c`, `src/rf_server.c`, `tests/toy/toy_family.c`,
  `tests/test_server_toy.py`); hardened `src/rf_video.c` with `$TMPDIR`, `file:` input prefix +
  `-protocol_whitelist`, `poll()` read deadlines with `SIGTERM`→`SIGKILL` teardown, and
  float-to-int overflow guards; added `fuzz/fuzz_video.c` + seed corpus; synced `README.md`,
  `docs/architecture.md`, `src/rf_chat.h`, `src/main.c` usage text, and `CMakeLists.txt` with
  Muse Glimmer 1.5, video, DSA, `n_draft_max = 15`, and `32 MiB` default `max_body`.
  [Entry](2026-12-22-quick-wins.md).
- **Lossless speculative rejection sampling (DFlash-2 & MTP)**: added 16-candidate
  Leviathan/Chen rejection sampling (`rf_sample_verify` and shared `rf_sample_topk_draft` in
  `src/rf_sample.{h,c}`, `rf_dflash_walk_sample` in `src/rf_dflash_walk.{h,c}`,
  `draft_sample`/`verify` hooks and `cheap_verify ? 0.0f : p_min` MoE cut in `src/rf_spec.{h,c}`,
  wired into Muse Glimmer 1.5 DFlash-2, Qwen4 DFlash-2 & MTP, NemoChonk MTP via shared
  `rf_top_k` with context-row remapping, and `rf_server.c`) with zero `.hip` changes. Measured
  (`release`, 2026-12-22): Muse Glimmer 1.5 (`temp=1.0, top_p=0.95, top_k=64`) `thinking`
  `20.9 → 26.2 tok/s` (`+25.4%`) and `code` `41.4 → 57.3 tok/s` (`+38.4%`); NemoChonk 95B-A7B
  MTP (3-seed avg, `temp=1.0, min_p=0.005`) `thinking` `41.1 → 50.4 tok/s` (`+22.6%`, 97% of
  greedy) and `code` `50.9 → 56.2 tok/s` (`+10.4%`).
  [Entry](2026-12-22-rejection-sampling.md).
- **VGPR headroom, video selection/cancellation, and server/constraint splits**: reclaimed 27–135
  VGPRs across all five ≥241-VGPR kernels in `nemochonk_attention.hip` (`256→229`, `256→205`,
  `252→117`) and `vision_attention.hip` (`252→223`, `241→195`, 0 scratch), cutting `qwen4_16060`
  vision attention `1286.0 → 1149.0 ms` (`+11.9%`, `31.0 TFLOP/s`) and `nemochonk_8320`
  `698.0 → 655.7 ms` (`+6.5%`); added balanced-tree `ffmpeg` `select` + `-frames:v` + mid-stream
  client-disconnect cancellation in `rf_video.{h,c}`; split `rf_chat_constraint.c` (3 files) and
  `rf_server.c` (4 files) along internal boundaries, removed `g_quiet`/`g_cors` globals, and
  isolated `s->busy->failures` across concurrent `GET` requests in `serve_others()`.
  [Entry](2026-12-22-vgpr-video-modularity.md).
- **NVMe / disk KV+state cache persistence (`--cache-dir`, `--cache-max-gb`)**: added
  `rf_kvcache.{h,c}` (atomic `RFKV0001` store, model+draft SHA-256 fingerprinting, 128-bit
  streaming integrity verification, LRU eviction, corrupt-file auto-unlink) and chunked GPU
  streaming (`rf_gpu_save_device` / `rf_gpu_load_device`) across all five model families
  (NemoChonk+MTP, Qwen4+MTP/DFlash2, Muse+DFlash2, Inkling+DSpark, Toy), persisting
  `RF_SNAPSHOT_HEAD`/`RF_SNAPSHOT_REPLY` checkpoints as well as evicted and unloaded slots.
  On NemoChonk-95B (`14,258` tokens, `187 MiB`), saves take `0.05 s` (`3.7 GB/s`) and
  cold-restart restore takes `0.08 s` (`2.3 GB/s`), cutting Turn-2 prompt time from
  `16.90 s → 0.21 s` (`80×`) with bit-exact greedy parity.
  [Entry](2026-12-22-kvcache.md).
- **Non-blocking model loads & slow-client isolation (`src/rf_server.c`)**: secondary/evicted
  model loads in `rf_serve` now execute `rf_engine_open()` on a worker thread with pipe-based
  event-loop wakeup (`serve_others_once`), keeping `GET /health` and `GET /v1/models` live in
  <1 ms during 2–15 s loads; `rf_srv_send_all()` now also services other connections' light
  requests while waiting on a stalled busy client's TCP send window (`EAGAIN`), separated from
  non-reentrant `send_bytes()` with zero call-graph cycles. Verified under TSan in
  `tests/test_server_toy.py`.
- **API & CLI ergonomics**: added OpenRouter nested `reasoning: {"effort", "enabled", "exclude"}`
  support across all four chat formats (`src/rf_chat.c`, `src/rf_server_endpoints.c`), constant-time
  `--api-key` / `RIFOSH_API_KEY` authentication (`Authorization: Bearer` + `x-api-key`, warning on
  unauthenticated non-loopback `--host`), native Anthropic Messages API (`POST /v1/messages` in
  `src/rf_server_anthropic.c` with system/thinking/vision/tools/tool_result/SSE streaming and KV
  prefix reuse), and CLI `rifosh generate` sampling flags (`--temp`, `--top-p`, `--top-k`,
  `--min-p`, `--seed`, plain and rejection-sampled speculative decoding).
- **Modularity & boilerplate cleanup (state-review sections 2–3)**: converted
  `struct rf_chat_specials` to a per-format tagged union and moved special-token lookup and
  `starts_in_think` onto `struct rf_chat_ops` (`rf_chat_specials_load`,
  `rf_chat_starts_in_think`); factored shared family-adapter helpers (`rf_engine_fail`,
  `rf_engine_is_lookup`, `rf_engine_vision_done`, single-chunk `prefill_embd`) into
  `rf_engine_model.h` / `rf_engine.c` (`-290` LOC across `rf_engine_*.c` and `toy_family.c`);
  extracted shared ViT loader/scratch/GEMM/trace/progress helpers into `src/rf_vision_common.{h,c}`
  (`-367` LOC across `rf_*_vision.c`, 0 layer violations across 182 files); fixed `-isystem`
  argument parsing in `tools/mutate.py` and pruned 56 orphaned entries from
  `tests/surviving_mutants.txt`.
- **Realtime hardware & LLM metrics API (`GET /v1/metrics`, `GET /v1/metrics/stream`)**: added
  `src/rf_server_metrics.c` + `rf_kvcache_stats()` exposing live server/LLM state (`idle`,
  `loading`, `encoding`, `prefilling`, `generating`, active prefill/encode/decode progress,
  live tok/s, queue depth, KV slot usage, NVMe cache size) and Linux Strix Halo CPU/GPU/APU
  sysfs+`/proc` telemetry (GPU busy/sclk/PPT watts/temp/VRAM/GTT, CPU busy/temp/freq/loadavg,
  RAM/RSS, NVMe temp) as both one-shot JSON and non-blocking SSE (`interval_ms=100..10000`),
  open without `--api-key` and respecting `--cors`.
- **Botface session analysis fixes (telemetry stall, NVMe KV cache, NemoChonk prefill alignment,
  fused Q4_K MoE tail, draft telemetry)**: moved the `38.5 ms` NVMe hwmon temp read to a 5 s
  background thread + 2 s cpufreq cache (`GET /v1/metrics` `40.3 → 0.21 ms` median on host) and
  set `TCP_NODELAY`; made `rf_kvcache`'s `ensure_dir()` recursive (`mkdir -p`), logged save
  failures, and dropped the redundant pre-decode `reply` disk checkpoint save; aligned
  `prefill_step` to the engine (`1536` for NemoChonk instead of `2048`); added fused
  `rf_nemochonk_q4_k_relu2` and `rf_nemochonk_moe_tail_q4_k` kernels (`moe_tail_q4_t1`:
  `2341 µs` / `199.3 GB/s`, `moe_tail_q4_t4`: `3319 µs` / `140.6 GB/s`; `nemochonk-q4k` decode
  `49.2 tok/s` plain / `62.4 tok/s` MTP drafted); exposed `tokens_per_round` and draft stats in
  `/v1/metrics`, `timings`, and server logs. [Entry](2026-12-23-session-analysis-fixes.md).

- **EXL3 (ExLlamaV3 / QTIP trellis quantization) support and optimization for Muse Glimmer 1.5
  30B, Inkling 2 Mini, and Qwen4 35B-A3B**: added CPU reference & ring-trellis decoder with
  exact MUL1 LUT (`src/rf_exl3.{h,c}`), zero-copy sharded safetensors reader
  (`src/rf_safetensors.{h,c}`, fuzzed by `fuzz/fuzz_safetensors.c`), HuggingFace
  `tokenizer.json` loader (`rf_tokenizer_load_hf`), and zero-scratch `gfx1151` dense
  (`src/kernels/exl3.hip`) and MoE (`src/kernels/exl3_moe.hip`) kernels covering all 11
  bitrates and 3 codebooks (full-rate `v_pk_mul_lo_u16`/`v_mad_u32_u16` hash, 8-`ds_bpermute`
  + DPP `quad_perm` B transpose, barrier-free WMMA16, adaptive `MTILES = 2/4/8` prefill,
  multi-segment dense + fused SwiGLU/had128, dual gate+up MoE with absorbed split-K `had_out`,
  split-K=4 grouped MoE, `pack64` 64-pick unified MoE prefill GEMM, BF16 Inkling controllers /
  Qwen4 routers, Qwen4 GDN `k_head_grouped` ordering, and 128-shard host-mmap'd PLE streaming).
  Measured (`bench_engine --prompt 512 --tokens 64 --reps 3`, median of 3, `release`,
  2026-12-24): Muse Glimmer 1.5 30B EXL3 3.5bpw **`514.3 tok/s` prefill** (+5.3% over NVFP4
  `488.5`), **`15.4 tok/s` plain decode** (+11.6% over NVFP4 `13.8`), and **`183.5 tok/s`
  DFlash-2** (+4.3% over NVFP4 `176.0`); Inkling 2 Mini EXL3 `sc_3.10bpw` (`11.1 GB` vs
  `15.1 GB` Q4_K_M) **`54.3 tok/s` plain decode** (+4.8% over Q4_K_M `51.8`), `1069.0 tok/s`
  prefill, and `52.4 tok/s` DSpark `T=1` base; Qwen4 35B-A3B EXL3 `3.17bpw` (`14.5 GB` GPU
  trunk vs `21.5 GB` Q4_K_M) `1696.8 tok/s` prefill, `55.6 tok/s` plain decode (higher eff.
  BW than Q4_K_M's `61.3` despite +13.2% more bytes/tok in 7-bit dense weights), **`176.7 tok/s`
  MTP** (+10.4% over Q4_K_M `160.1`), and **`241.9 tok/s` DFlash2** (+24.4% over Q4_K_M
  `194.4`). [Entry](2026-12-24-exl3.md).
- **Muse Glimmer 1.5 prefill, packed Q4 Global KV, shared-prefix slots, and serving upgrades**:
  added `BK = 64` adaptive `TokTiles = 4/8` NVFP4 prefill WMMA (`muse.nvfp4_ffn_t512_ms`
  `14.27 → 11.91 ms`, -16.5%; NVFP4 end-to-end prefill **`487.5 → 568.5 tok/s`** at 512 tok,
  **`471.4 → 536.2 tok/s`** at 8K, **`490.6 tok/s`** at 32K), Shared-KV Split-K WMMA DFlash-2
  attention (`0.047 ms/layer` at 2K), cached pruned-head `active_ids` uploads, fused DFlash-2
  K+V prefill injection, and 512-token `.prefill_step`; added 16-row LDS-shared GQA
  (`gqa16_wmma_split16_kernel`), dynamic Global Split-K sizing (`pick_dynamic_global_kps`), and
  packed 4-bit per-32 FP16-scale Global KV (`muse.gqa16_q4_t16_32k_ms` `0.58 → 0.428 ms`,
  -26.2%, **3.56× smaller** Global KV in RAM and NVMe cache: `1.66 → 0.47 GiB`/slot at 128K;
  `test_muse_swa` greedy-exact against llama.cpp CPU F16 with `worst KL = 0.00675`; 32K drafted
  decode **`164.3 tok/s`**); added refcounted zero-copy shared-prefix Global KV slabs
  (`muse_kv_slab`) + valid-only snapshot cloning on Muse and `base_slot` BPE prefix adoption
  across all families; added `libwebp` WebP image decoding (`image/webp`) and tightened hybrid
  suffix-lookup preemption + exponential miss backoff in `rf_spec.c`.
  [Entry](2026-12-26-muse-perf-and-serving.md).
- **NemoChonk DFlash2, small-tile WMMA16 & imatrix hybrid requant**: added native
  `DFlash2DraftModel` safetensors drafter support for NemoChonk (`rf_nemochonk_dflash.{h,c}`,
  `kernels/nemochonk_dflash.hip`, 4-tap `rf_dflash_conv`, top-32 selector walk, `block_readout`
  taps `[0,10,19,29,39]`, NoPE layer 4, 5 SWA KV rings, zero-scratch WMMA Split-K non-causal
  3:1 GQA); cut DFlash2 draft latency **3.68×** (`25.34 → 6.88 ms`) via on-load `Q8_0`
  quantization (`1.58 → 0.84 GB`) and 64-row small-tile `rf_gemm_wmma16_segments` dispatch for
  40-CU saturation; rebuilt hybrid `MXFP4_MOE-Q4K` and `MTP Q4_K` with Unsloth's imatrix
  (`-27.9%` mean KLD vs stock, `60.9–62.3 tok/s` sampled agent coding/thinking, `70.6–85.8 tok/s`
  greedy code). [Entry](2026-12-27-nemochonk-dflash2-and-imatrix.md).
- **NemoChonk Adaptive Tree-MTP**: added bit-exact GPU tree verification kernels
  (`rf_nemochonk_conv_tree`, `rf_nemochonk_delta_tree`, `rf_nemochonk_attention_tree`,
  `rf_nemochonk_indexer_score_tree`; zero scratch), lossless multi-child SpecInfer/EAGLE-2
  rejection sampling (`rf_sample_verify_tree`, `rf_sample_topk_draft_next`), batched beam-2
  Tree-MTP drafting (`rf_nemochonk_forward_draft_tree`) with zero-overhead linear fallback when
  unbranched, and KV/GDP/MTP winning-path compaction (`rf_nemochonk_forward_keep_tree`); lifts
  imatrix `MTP Q4_K` (`4 / 0.30`) to **`74.85 tok/s`** (`+5.5%`, `2.83 AL`) on verbatim code
  edits and **`61.88 tok/s`** (`+3.9%`, `1.97 AL`, 3-seed mean) on `effort=high` thinking while
  staying bit-identical on greedy decode. [Entry](2026-12-27-nemochonk-tree-mtp.md).
- **NemoChonk roofline optimizations (RaBitQ `ScreenHead`, sparse `ColGemv` + paired MXFP4
  `down_exps`, full-vocab sign shortlist MTP head + `VerifyPlanner`, 4096-token prefill)**: added
  zero-scratch RaBitQ 1+2-bit Walsh-Hadamard LM-head screening (`kernels/nemochonk_screen.hip`,
  greedy & unconstrained `min_p`-only sampled), ReLU² sparse column-major `ColGemv` + in-place
  zero-extra-VRAM pair-plane MXFP4 `down_exps` skipping ~75% zero pair-planes
  (`kernels/nemochonk_sparse.hip`, `rf_moe_gemm_mxfp4_paired`), full-262k-vocab 1,536-col 1-bit
  sign shortlist + exact `GatherGemv` MTP head (`kernels/nemochonk_draft_head.hip`) with
  calibrated logistic `VerifyPlanner`, and 4,096-token prefill (`RF_MOE_SORT_MAX_PICKS = 40960`,
  fused `rf_moe_gemm_mxfp4_relu2_f16`, 0-ULP bit-exact wave-local `delta_prefill_kernel`,
  dense/sparse MQA split at `IDX_TOP_K = 2048`). Quiet GPU (`release`, 2026-12-27,
  `MXFP4_MOE-Q4K` + imatrix `MTP Q4_K`): plain decode **`48.0 → 59.5 tok/s`** (`+24.0%`, `57.9`
  at 8k; stock `Q8_0` `37.0 → 44.4 tok/s`), 8k prefill **`1,174 → 1,304 tok/s`** (`+11.1%`),
  Tree-MTP greedy verbatim edit **`74.9 → 105.7 tok/s`** (`+41.2%`), greedy quicksort **`85.3
  tok/s`** (byte-exact vs plain), sampled code `T=0.7` **`57.3 → 74.1 tok/s`** (`+29.2%`), and
  sampled prose `T=1.0` **`54.6 → 75.0 tok/s`** (`+37.3%`).
  [Entry](2026-12-27-nemochonk-roofline.md).
- **NemoChonk Nano pre-ReLU² RaBitQ `up_exps` screening** (`src/kernels/nemochonk_up_screen.hip`):
  1+2-bit Walsh-Hadamard (`3 × 256`) rotated sketch over all 28 routed MXFP4 `up_exps` layers
  (`10.94 GiB` with 8 GiB VRAM headroom guard, `z1=z2=1.2, tau=0.25`, `mean KL = 0.0046`, 0-ULP
  batch-invariant across `T=1..8`, zero-LDS Pass 2, 0 VGPR scratch). Lifted `MXFP4_MOE-Q4K`
  plain decode **`59.5 → 64.2 tok/s`** (`+7.9%`; `57.9 → 62.3` at 8k; stock `Q8_0`
  `44.4 → 47.1 tok/s`), Tree-MTP greedy verbatim edit **`105.7 → 116.6 tok/s`** (`24.9 ms/pass`),
  greedy quicksort **`85.3 → 86.9 tok/s`** (byte-exact vs plain), and sampled code `T=0.7`
  **`74.1 → 76.2 tok/s`**. True post-attention probing ruled out `up_shexp` (`52.3% <= 0`, too
  dense) and `dense_up` (`< 0.15 ms/tok` max on Q4_K).
  [Entry](2026-12-27-nemochonk-up-screen.md).
- **NemoChonk Nano lossless column-major `ColQ4K` sparse FFN down**
  (`src/kernels/nemochonk_sparse.hip`): exact 4.5 bpw column-major `Q4_K` (`qs[k][rows/2]` +
  SoA `hdr[sb][4][rows]`, single-pass `T=1..8`, 16 slots, 0 VGPR scratch, 0-ULP batch-invariant)
  across all 4 `dense_down` layers (replacing lossy `ColQ8`, saving `79.5 MiB` VRAM) and all 28
  `down_shexp` layers + MTP. Lifted `MXFP4_MOE-Q4K` plain decode **`64.2 → 64.9 tok/s`**
  (`62.3 → 62.9` at 8k) and Tree-MTP greedy verbatim edit **`116.6 → 129.4–130.4 tok/s`**
  (`7.7 ms/tok`, `84.4%` acc, `3.31 tok/pass`), cutting sampled Tree-MTP verify latency by
  `9–15%` per pass with zero quality loss (`< 1e-5` vs dense `Q4_K`).
  [Entry](2026-12-28-nemochonk-col-q4k.md).
- **NemoChonk Nano MTP block-40 `up_screen`, single-group wide MoE (`T = 1..16`), and lookup
  burst gating** (`src/kernels/nemochonk_sparse.hip`, `src/kernels/nemochonk_up_screen.hip`,
  `src/rf_spec.c`): added RaBitQ `up_screen` on MTP block 40 (~390 MiB), widened 0-ULP exact
  single-group MoE verify to `T = 1..16` (`RF_NEMOCHONK_MOE_MAX_PICKS = 160`, cutting `T = 7`
  `37.34 → 34.67 ms` and beating dense WMMA up to `T = 14`), and gated MoE lookup bursts
  (`match_len >= 7 → 6 drafts` at the `T = 7` sweet spot). Lifted Tree-MTP 5-workload mean
  **`100.8 → 104.4 tok/s`** (`+3.6%`, `quicksort_g +10.3%`, `code_t0.7 +8.4%`). Ruled out
  approximate MTP top-`K < 10` routing and unbounded `T = 16` lookup bursts.
  [Entry](2026-12-28-nemochonk-wide-batch-and-mtp-screen.md).
- **NemoChonk Nano `NVFP4` DFlash2-Code & shared 262k `sign_head`** (`src/rf_nemochonk_dflash.c`,
  `src/rf_nemochonk.c`): on-load per-tensor-scaled `RF_NVFP4` (4.5 bpw, `~854 → ~455 MiB`,
  `1.88×` smaller) for DFlash2 plus shared 51 MiB 1-bit `sign_head` for full 262,144-vocab
  drafting. Lifted DFlash2-Code 5-workload mean **`80.9 → 87.2 tok/s`** (`+7.8%`, `quicksort_g
  +22.3%`, `prose_t1.0 +13.5%`, `verbatim_code 154.5 tok/s`).
  [Entry](2026-12-28-nemochonk-dflash2-nvfp4-and-wmma.md).
- **NemoChonk Nano chunkwise parallel WY-WMMA Gated Delta Rule prefill**
  (`src/kernels/nemochonk_delta_wy.hip`): 2-stage chunkwise parallel WY-WMMA (`CT = 16`,
  `M = 48`, `TILE_CHUNKS = 16`, 13.3 MiB MALL-resident scratch, 0 VGPR scratch) cutting
  standalone 32-layer GDP prefill @ `T = 4096` **`435.0 → 146.5 ms` (`2.97×`)**, lifting
  end-to-end `MXFP4_MOE-Q4K` 4096-tok prefill **`1,357.7 → 1,529.8 tok/s` (`+12.7%`)** and
  8192-tok prefill **`1,339.0 → 1,486.7 tok/s` (`+11.0%`)** at golden parity **`KL = 1.03e-8`**.
  Ruled out WMMA 16-wide K-tile skipping in `moe_gemm_down_paired_kernel` (`0.23%` all-zero
  16-wide tiles on real 2048-token prefill despite `86.7%` elementwise zeros).
  [Entry](2026-12-28-nemochonk-delta-wy-prefill.md).
- **NemoChonk Nano role-aware asymmetric `Q3_A` GDP projections**
  (`src/kernels/nemochonk_q3a.hip`): on-load 3.50-bpw asymmetric affine `Q3_A` (`g = 32`,
  `112 B / 256` weights, `0x3C003C00` FP16 `v_dot2_f32_f16`, 0 B scratch, 0-ULP batch-invariant
  across `T = 1..16`) for all 32 GDP layers' `q, k, v, gate` (`972 → 756 MiB` on `Q4_K`,
  `1,824 → 756 MiB` on stock `Q8_0`), cutting cold-DRAM GDP matvec `11–30%` across `T = 1..8`.
  Lifted `MXFP4_MOE-Q4K` plain decode **`64.9 → 68.9 tok/s`** (`+6.2%`), Tree-MTP 5-workload
  mean **`104.4 → 107.6 tok/s`** (`+3.0%`, `code_t0.7 115.0`, `verbatim_code 156.9`),
  DFlash2-Code mean **`87.2 → 89.3 tok/s`** (`verbatim_code 157.4`), and stock `Q8_0`
  `MXFP4_MOE.gguf` plain decode **`~46.5 → 58.6 tok/s`** (`+26%`, Tree-MTP **`99.4 tok/s`**
  mean at `mean_KL = 0.00168`, `32/32` top-1). Also established via cold-DRAM benchmarks that
  `up_screen` MXFP4 already beats EXL3 on `up_exps` and RaBitQ-screened `Q8_0` LM head adds
  only `+0.033 ms` greedy over `Q6_K`.
  [Entry](2026-12-28-nemochonk-asymmetric-quant-and-q3a.md).
- **Server BPE prefix adoption fix** (`src/rf_server_media.c`): restricted `plain` span overlap
  rejection in `match_cached_token()` to control tokens (`rf_tokenizer_is_control`), fixing
  missed KV prefix cache adoption across `[AVAILABLE_TOOLS]` (`}]`) on NemoChonk and (`}\n`) on
  Qwen4, with a 2-turn NemoChonk tool-use regression test in `tests/model/test_server.py`.
- **NemoChonk Nano Round 2 (Ventures 7–10)** (`nemochonk_screen.hip`, `nemochonk.hip`,
  `nemochonk_q3a.hip`, `nemochonk_attention.hip`, `moe_q4_k.hip`):
  - *Venture 7 (deduplicated two-stage LDS-staged RaBitQ LM-head screen)*: row-deduplicated
    `(active_mask << 24) | row`, separate Pass 2 / Pass 3 kernels, and LDS-staged `Q6_K` exact
    dot (0-ULP exact, 0 scratch), cutting `min_p = 0.005` `T = 5/7` LM-head latency **`-30.2% /
    -31.3%`** (`2.037 → 1.421 ms`, `2.535 → 1.741 ms`) and high-entropy early tokens **`2.45×`**
    (`15.56 → 6.36 ms`). [Entry](2026-12-28-nemochonk-screen-dedup.md).
  - *Venture 8 (hot-path micro-fusions & HIP graph study)*: 4 bit-exact, 0-scratch fusions
    (`hc_read_norm_q3a` + `q3a_gdp_tokens`, wave-only `route` + `route_group`,
    `moe_weighted_sum_norm`, `kv_store`, skip duplicate `hc_head_read` in `output()`), cutting
    launches **`758/786 → 650`** per pass and lifting Tree-MTP 5-workload mean **`106.6 → 108.8
    tok/s`**. Monolithic `hipGraphLaunch` regressed `-29.5%` to `-52.7%` at `T = 1` on ROCm 10.2
    `gfx1151` and was dropped. [Entry](2026-12-28-nemochonk-fusions-and-graphs.md).
  - *Venture 9 (suffix-grafted Tree-MTP & planner audit)*: confirmed `n_draft = 4` optimal,
    ruled out short-suffix (`match_len = 3..4`) grafting (`+0` accepted tokens), and ruled out
    steeper `VerifyPlanner` curves (`code_t0.7` regressed `-14.8%`).
    [Entry](2026-12-28-nemochonk-venture9-tree-planner.md).
  - *Venture 10 (`Q4_K` schedule tuning, `Q2_A` probe, union `up_screen`)*: single-sync dynamic
    LDS `sums[]` + `R = 2` + `sched_barrier` in `q4_k_accum` (`q4_k_relu2` `+11.6%` to `+33.7%`
    at `T = 3..8`, `-0.89 ms` at `T = 7`) and `segment_plans` retune at `T = 3, 8` (`-5.5% /
    -5.9%`), lifting NemoChonk `MXFP4_MOE-Q4K` Tree-MTP 5-workload mean **`108.8 → 110.9 tok/s`**
    (`verbatim_code 163.7 tok/s`, 0-ULP exact, 0 scratch). Bounded negatives: `Q2_A` on `GDP q+k`
    (`mean_KL = 0.0271` vs `0.0098` for `Q3_A`) and pair-deduplicated `up_screen` Pass 2 (`-4.1%`
    to `-4.9%` vs MALL-absorbed Pass 2).
    [Entry](2026-12-29-nemochonk-venture10-q4k-q2a-upscreen.md).
- **Venture 11: Cross-model backports to Qwen4 35B-A3B and Inkling 2 Mini**
  (`src/kernels/qwen4_delta_wy.hip`, `src/rf_screen.h`, `src/kernels/lm_screen.hip`):
  - *Qwen4 WY-WMMA DeltaNet prefill*: `CT = 16`, 8.25 MiB MALL-resident scratch (0 extra VRAM),
    active for `n >= 64`, lifting 1024-tok prefill **`1922.8 → 2062.7 tok/s`** (`+7.3%`).
  - *Model-agnostic RaBitQ LM-head screen* (`k = 2048` / `2304`, `Q6_K` / `Q4_K` / `Q8_0`,
    arbitrary `rows`, exact `logit_softcap`): lifted Qwen4 `Q4_K_M` decode **`61.2 → 67.2 tok/s`**
    (`+9.8%`), MTP drafted **`171.8 → 185.0 tok/s`** (`+7.7%`, 5.05 kept unchanged), DFlash2
    **`192.5 tok/s`** (5.68 kept); lifted Inkling `Q4_K_M` decode **`52.0 → 55.9 tok/s`**
    (`+7.5%`), DSpark drafted **`121.5 → 125.6 tok/s`** (`+3.4%`, 5.35 kept unchanged).
    [Entry](2026-12-29-qwen4-inkling-backports.md).
- **Continuous batching across all four model families** (`src/rf_engine.h`, `src/rf_spec.c`,
  `src/rf_server.c`, `src/rf_server_sched.c`, `src/rf_*_forward.c`, `src/rf_engine_*.c`, zero
  `.hip` kernel changes): added `rf_engine_step_batch()`, incremental `struct rf_spec_stepper`,
  non-blocking `POLLOUT` per-connection output buffering with slow-client backpressure, and a
  continuous-batching scheduler that interleaves 256-token prefill chunks with multi-slot
  batched decode and dynamic draft budgeting. Measured on quiet GPU (`--slots 4`, exact B=1 vs
  B=4 parity on all 8 configs):
  - **Muse NVFP4**: plain `13.6 → 23.1 (B=2) → 42.9 tok/s (B=4, 3.15×)`, DFlash2 `21.9 → 39.4
    → 56.9 tok/s (2.60×)`; 16-tok sidecar finishes in `1.55s` / `0.91s` mid-200-tok turn.
  - **NemoChonk MXFP4**: plain `55.3 → 90.4 → 128.6 tok/s (2.33×)`, MTP `67.4 → 119.0 → 131.9
    tok/s (1.96×)`; sidecar `0.44s` / `0.37s`.
  - **Inkling Q4_K_M**: plain `43.7 → 68.7 → 87.2 tok/s (2.00×)`, DSpark `56.7 → 67.8 → 86.5
    tok/s (1.53×)`; sidecar `0.57s` / `0.69s`.
  - **Qwen4 Q4_K_M**: plain `66.3 → 97.9 → 119.4 tok/s (1.80×)`, MTP `91.4 → 118.5 → 132.7
    tok/s (1.45×)`; sidecar `0.50s` / `0.38s`.
  [Entry](2026-12-30-continuous-batching.md).
- **Long-context NemoChonk DSA, sparse LM-head return, and async NVMe KV saves**
  (`src/rf_kvcache.c`, `src/rf_server_cache.c`, `src/rf_server_sched.c`, `src/rf_sample.c`,
  `src/kernels/nemochonk_attention.hip`, `src/kernels/nemochonk_screen.hip`,
  `src/rf_nemochonk_forward.c`):
  - *Non-blocking NVMe KV saves*: two-phase host-RAM capture + background writer thread,
    emitting `[DONE]` before saving, raising periodic checkpoint delta `256 → 8192` tokens,
    and selective `kvwrite_drain_longer` so hot-RAM turns never stall (`0.0–0.1 ms` post-token
    tail at 97K ctx, down from `1.55–4.14 s` in Dec 29–31 logs).
  - *Split-FP16 WMMA DSA indexer + per-row INT8 `idx_k` cache + 2-level parallel radix select +
    MTP draft key reuse*: `idx_k` shrunk `256 → 132 B/pos` (`1.94×`, `test_nemochonk_dsa`
    exact tokens & `KL = 3.53e-7`); `bench_nemochonk` `dsa_96k_t4` **`3377.6 → 1968.5 us`**
    (`1.72×`), `dsa_96k_t1` **`1662.3 → 1362.0 us`** (`1.22×`), `dsa_pref_96k`
    **`126.1 → 117.4 ms`**; 8-layer 196K `T=4..7` DSA **`2.47×–2.75×`** (`-4.90` to `-7.47
    ms/pass`).
  - *Sparse-survivor LM-head return*: ~9.2 KiB inline D2H + `rf_sample*_sparse` eliminates
    1–5.24 MB full-vocab D2H/CPU scans on `min_p` turns (`96.1 tok/s` sampled vs `96.3 tok/s`
    greedy at 1.5K; `85.7–98.0 tok/s`, `22.4–24.9 ms/rd` at 97K ctx; 96K prefill `1,265 tok/s`).
  [Entry](2027-01-01-long-context-and-async-kv.md).
- **Commit gate speedup with zero coverage loss** (`CMakeLists.txt`, `CMakePresets.json`,
  `tools/changed_tests.py`, `tools/check.sh`, `tests/test_server_toy.py`, `tests/model/golden.c`,
  `tests/model/test_*_golden.c`, `tests/model/test_nemochonk_spec.c`, `tests/CMakeLists.txt`):
  - Added `"muse"` to `FAMILIES` in `tools/changed_tests.py` and enabled
    `-ffunction-sections -fdata-sections -Wl,--gc-sections` on non-coverage builds so edits to
    shared core files (e.g. `rf_kvcache.c`) no longer invalidate untouched golden/spec/vision
    ELF hashes (`30/106` selected on `rf_kvcache.c` edit, `12/106` on NemoChonk-only edit — 0
    Inkling, 0 Qwen4, 0 Muse).
  - Split `test_server_toy.connections` (`34.6 s`) into 5 parallel CTest groups and raised
    CTest `jobs` `8 → 16`: `release` fast tests dropped **`35 s → 11.6 s`** (`3.0×`), CPU
    sanitizer suites dropped **`35–38 s → 9–12 s`** (`3.2×`).
  - Upgraded `tests/model/golden.c` to cache up to 4 dumps per process and merged 6 duplicate
    multi-reload GPU model test binaries (`test_muse_swa` → `test_muse_golden`,
    `test_nemochonk_mtp`/`_dsa` → `test_nemochonk_golden`, `test_nemochonk_spec_dflash` →
    `test_nemochonk_spec`, `test_qwen4_qsa`/`_mtp` → `test_qwen4_golden`), cutting
    `family_nemochonk` from **`285 s → 233.4 s`** (`-51.6 s`) on a single 55 GiB model load.
  - Parallelized `tools/check.sh` preset builds (`gcc` + `tidy`, then `asan` + `msan` + `tsan`
    + `fuzz`), saving ~43 s on full multi-preset rebuilds. Full clean `check.sh commit` dropped
    from `919 s` to `861 s`, and typical single-family incremental gates dropped from `~503 s`
    to `~245–265 s`.
- **Cross-family backports, VGPR headroom, and hygiene** (`src/kernels/lm_screen.hip`,
  `src/rf_inkling_draft.c`, `src/kernels/inkling_draft.hip`, `src/kernels/nemochonk.hip`,
  `src/kernels/gemm.hip`, `src/kernels/inkling_attention.hip`, `src/rf_server.c`,
  `tests/test_http.c`, `tests/test_sample.c`, `tests/model/test_server.py`, `docs/`, `notes/`):
  - Backported inline sparse-survivor LM-head return (`rf_lm_screen_read_sparse`) to Qwen4 and
    Inkling, avoiding 1–8 MB dense D2H logit copies on screened `min_p` rounds.
  - Backported lossless top-K rejection sampling (`rf_inkling_draft_block_sample`) to Inkling
    DSpark so all four model families share `rf_sample_topk_draft` + `rf_sample_verify`.
  - Reclaimed VGPR headroom on the top 3 kernels near 256 (`moe_tail_q4_k_kernel<8u>` `251 →
    239`, `inkling_attention.hip::attention_kernel<5u>` `249 → 239` & `<4u>` `246 → <230`,
    `gemm_bf16_k16_kernel` `246 → <230`, max VGPR across all kernels `251 → 244`).
  - Flattened control bytes in `rf_srv_say()` against log/escape injection, added Qwen4
    DFlash2 HTTP coverage in `test_server.py`, closed real mutation-test gaps in `test_http.c`
    (`rf_http.c` `94.3%` killed, all 14 remaining survivors triaged) and `test_sample.c`
    (`+60` mutants killed to `72.1%` across sparse/rejection/top-K draft paths, baseline
    refreshed in `tests/surviving_mutants.txt`), and synced `backlog.md`, `progress.md`, and
    `docs/architecture.md`.
- **Packed Q4 KV cache, INT8 QSA indexer, zero-copy shared-prefix slabs, and NemoChonk 4-wave
  WMMA decode attention** (`src/kernels/nemochonk_attention.hip`, `src/rf_nemochonk_forward.c`,
  `src/kernels/qwen4_attention.hip`, `src/kernels/qwen4_prefill.hip`, `src/rf_qwen4_state.c`,
  `src/rf_qwen4_forward.c`, `src/rf_qwen4_forward_dflash.c`, `tests/family_suite.c`):
  - *NemoChonk 4-wave D-split WMMA decode/batch attention (`rf_nemochonk_attention_wmma`)*:
    handles dense, sparse DSA, and dense tree in F16 and packed per-32 symmetric INT4 KV
    (`144 B/row`, `3.56×` smaller K/V, `2.75×` smaller total KV + NVMe state: `1.27 → 0.46
    GiB`/128K slot w/ MTP), 0-ULP batch-invariant, 0 scratch across all 1,316 kernels.
    `bench_nemochonk`: `attention_16k` `1337.6 → 1002.1 µs` (F16) / **`575.4 µs`** (Q4,
    `2.32×`); `sp2k` `189.8 → 132.1 / 133.7 µs` (`1.44× / 1.42×`); `dsa_96k_t4` `1962.8 →
    1599.0 µs` (`-18.5%`). Exact greedy parity on golden + 2,282-tok DSA (`KL = 3.22e-7`). Also
    fixed `mtp_pass` inheriting `f->exact_batch = true` during `catch_up` after 4K+ prefill.
  - *Qwen4 packed per-32 INT4 K/V + per-row INT8 QSA pooled indexer*: `288 B/layer/tok` K/V
    (`3.56×` smaller) + `132 B/block` INT8 QSA keys (`1.94×` smaller; `2.74×` smaller total KV
    + NVMe state: `3.18 → 1.16 GiB`/128K slot w/ MTP). `bench_qwen4`: `attn_2k` `390.1 → 248.6
    µs` (`1.57×`), `attn_2k_t4` `1040.7 → 816.0 µs` (`-21.6%`), `qsa_96k` `600.4 → 152.0 µs`
    (`3.95×`, `213.5 GB/s`), `qsa_96k_t4` `900.7 → 351.8 µs` (`2.56×`). 32K `bench_engine`:
    `64.8 tok/s` plain / `197.8 tok/s` MTP drafted (NemoChonk 32K: `57.7` plain / `148.2` MTP).
  - *Refcounted zero-copy shared-prefix KV slabs (`nemochonk_kv_slab` 64-tok aligned,
    `qwen4_kv_slab` 32-tok aligned)*: cloned slots share immutable prefix slabs with zero copy
    and private tails (`4.4×` less RAM across 4 × 128K sessions sharing a 64K prefix), with
    prefix trimming on snapshot restore and split-slab NVMe save/load. Exact F16 fallback
    preserved under `llama_rounding || kv_f16`.
    [Entry](2027-01-01-kv-quant-shared-slabs-and-sparse-wmma.md).
- **NemoChonk Nano first-principles decode & prefill optimizations** (`src/rf_nemochonk_forward.c`,
  `src/kernels/nemochonk.hip`, `src/kernels/gemm.hip`, `src/kernels/nemochonk_attention.hip`,
  `src/kernels/nemochonk_sparse.hip`, `src/kernels/ops.hip`, 0 scratch across all 1,335 kernels):
  - *KV-only MTP prefix ingestion + eager prefill catch-up + fused `dual_rms_norm`*: skips Layer-40
    `wq`, DSA, MQA, `wo`, and 512-expert `1.6 GiB` MoE on historical `n_wait - 1` waiting tokens
    (storing only `K`, `V`, and INT8 `idx_k`) and catches MTP up eagerly at the end of
    `rf_nemochonk_forward_prompt`.
  - *DFS tree walk, fused `delta_gated`, and deferred deep-node GDP state writes*: walks verify
    trees in DFS order to keep linear edges in registers, fuses `gate_norm` (`-32` launches/pass,
    `94` VGPRs), defers depth `>= 2` (`40 MiB/node`) GDP state writes on `nb >= 5` passes to a
    compact `2,320 B/head` rank-1 log (`28×` smaller), and replays accepted steps `keep >= 3` in a
    single 32-layer `rf_nemochonk_delta_replay` launch (`93` VGPRs).
  - *Single-decode / wave-butterfly MXFP4 MoE prefill + 4-WG/WGP 13-bit DSA prefill*: decodes each
    32-weight MXFP4 block once for both WMMA halves in `moe_gemm_mxfp4_relu2_f16`, replaces `144`
    strided byte loads in `moe_gemm_down_paired` with `8` coalesced 64-bit loads + in-wave `8×8`
    byte butterfly transpose, widens `index_score_prefill` to 8 waves (`512 keys/WG`) with K
    prefetch, replaces 1024-thread `index_select` on long prefill with a 256-thread `32 KiB`
    (`4` WGs/WGP) 13-bit `float4` radix selector + 10-bit sub-bin refinement, and unifies sparse
    prefill MQA onto a `25.7 KiB` (`5` WGs/WGP) 4-wave D-split kernel (`dsa_pref_96k`:
    **`116.86 → 67.22 ms`**, **`1.74×`**).
  - *`0-ULP` fused `router_latent_q8_0` + wide-batch `ColQ4K` / `col_moe_tail`*: fuses BF16 router
    + `Q8_0` `latent_down` into one `320`-WG launch (`-29` launches/pass, `28–90` VGPRs) and
    upgrades `T = 5..8` `ColQ4K` to 1-float/lane 16-col wave-ballot prefetch + 1-barrier LDS
    `routed_x` staging (after ruling out lossy `3.50-bpw HQ3_A` / `4.50-bpw HQ4_A` on the `4×` MoE
    latent bottleneck due to MTP draft acceptance sensitivity).
  - *Measured (`MXFP4_MOE-Q4K` + `mtp-Q4K-imatrix`, quiet GPU)*: `bench_engine` prefill
    `512/4K/8K/32K` **`1247.5 → 1310.1` (`+5.0%`) / `1498.4 → 1595.3` (`+6.5%`) / `1424.5 →
    1588.6` (`+11.5%`) / `1355.6 → 1566.9 tok/s` (`+15.6%`)**; plain decode `4K/8K/32K`
    **`61.5 → 68.8` (`+11.9%`) / `54.1 → 68.9` (`+27.4%`) / `52.0 → 67.0 tok/s` (`+28.8%`)**;
    Tree-MTP drafted `512/4K/8K/32K` **`208.8 → 224.6` (`+7.6%`) / `148.5 → 240.6` (`+62.0%`) /
    `122.4 → 230.7` (`+88.5%`) / `115.2 → 225.7 tok/s` (`+95.9%`, `1.96×`)**; CLI `rifosh generate`
    (`0` bytes diff) greedy C23 quicksort **`78.87 → 90.09 tok/s` (`+14.2%`)** and sampled `[THINK]`
    **`80.34 → 86.26 tok/s` (`+7.4%`)**. [Entry](2027-01-01-nemochonk-first-principles.md).
- **Linux distribution & Strix Halo prerequisite flexibility** (`cmake/Rocm.cmake`,
  `CMakeLists.txt`, `CMakePresets.json`, `cmake/Warnings.cmake`, `src/rf_gpu_diag.[ch]`,
  `src/rf_gpu.[ch]`, `src/rf_image.c`, `tests/test_gpu_diag.c`, `README.md`, 1,335 / 1,335 kernel
  hashes unchanged):
  - Auto-discovers ROCm and HIP Clang across `$ROCM_PATH`, `/opt/rocm*`, and `/usr` (Fedora
    `lib64/cmake/hip` and Debian/Ubuntu multiarch `lib/*-linux-gnu/cmake/hip`), probes
    compiler-version-dependent flags, defaults `CMAKE_BUILD_TYPE=Release` and `RIFOSH_WERROR=OFF`
    for user builds (keeping `-Werror` in dev presets and `tools/check.sh`), adds
    `RIFOSH_BUILD_TESTS` / `RIFOSH_BUILD_BENCH` and `cmake --install`, and fixes `-Wunused-macros`
    + test failures when building without optional `libwebp`.
  - Adds Linux `/dev/kfd` & `/dev/dri/renderD*` permission hints, GPU ISA mismatch hints, and
    stock-Linux 50%-RAM `amdgpu` GTT cap (`ttm.pages_limit` / `amdgpu.gttsize`) diagnostics to
    `rf_gpu` and all GGUF/EXL3 loaders, covered by `test_gpu_diag`.
    [Entry](2027-01-02-linux-install-flexibility.md).
- **Native multi-shard split-GGUF loading & official `ggml-org` Qwen4 MTP helpers**
  (`src/rf_gguf.[ch]`, `src/rf_loader.c`, `src/rf_quant.[ch]`, `src/rf_qwen4.c`,
  `src/rf_inkling_model.c`, `src/rf_nemochonk.c`, `tests/test_gguf.c`, `tests/gpu/test_loader.c`,
  `tests/test_quant.c`, `tests/model/test_qwen4_model.c`, `README.md`, 1,335 / 1,335 kernel
  hashes unchanged):
  - `rf_gguf_open` and `rf_loader` now open and stream multi-shard `-00001-of-0000N.gguf` split
    checkpoints directly (zero-filling inter-shard alignment gaps, skipping host tables across
    shards, and dropping mapped pages per shard) without `llama-gguf-split --merge`.
  - `rf_quant` adds `RF_Q4_0` dequantization plus CPU `Q4_K` and `Q6_K` encoders, and `rf_qwen4`
    converts official `ggml-org/Qwen4-35B-A3B-GGUF` MTP helpers (`BF16`, `Q8_0`, `Q4_0`) across
    CPU pthreads on load into the ~536 MiB `Q4_K`/`Q6_K` GPU layout (`128.4 tok/s`, `86.1%`
    acceptance on `mtp-Qwen4-35B-A3B-BF16.gguf`, `15 / 15` `test_qwen4_spec` green).
  - Updated unsupported-quant loader messages with family checkpoint hints and documented exact
    Hugging Face repositories and `hf download` commands in `README.md` with MTP as sole
    recommended drafter for Qwen4 and NemoChonk.
    [Entry](2027-01-02-model-files-and-split-gguf.md).

## Next

What comes first. Everything else left open is in [backlog.md](backlog.md).

1. **Muse Glimmer 1.5 native Meta INT4 QAT safetensors**: peer Strix Halo engines reach
   `775–794 tok/s` prefill (`+55%` vs `490` NVFP4 / `514` EXL3) at ~15 GB VRAM while matching
   Meta's DFlash-2 training distribution natively.
2. **Qwen4 DFlash2 short-turn policy & decode bandwidth**: add a batch-cost draft cutoff and
   Q4_K DFlash2 layers (`+9%` sampled) so DFlash2 beats MTP on short sampled agentic turns,
   and audit Qwen4's remaining ~2 ms/tok decode bandwidth gap.
3. **Vision embedding persistence & Inkling two-tier KV auto-default**: persistent disk
   caching or tuning for repeated screenshot encodes (2.7% of Dec 29–31 session wall time),
   and validating Inkling's two-tier KV (`47.0 → 24.18 ms/tok` at 128K) on more texts to make
   it automatic past ~16K–32K context.

## Open questions

- ~~Does a read-only *file* mapping registered with `hipHostRegister` read at 240 GB/s like an
  anonymous one? That decides whether the model is mapped or copied.~~ Answered 2026-12-06
  ([audit](2026-12-06-audit.md#rejected-the-kernels-read-the-mapping-zero-copy)): decode reads it as fast (18.75
  against 18.83 ms a token), a 7998-token prefill is 15% slower, and the text differs. The
  model is copied.
- The kernels alone reach 220–232 GB/s (92–96% of the ceiling); launch gaps lose more than
  that. Is anything left in the kernels worth chasing before the gaps?

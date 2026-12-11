# 2026-12-04: long-context attention (split by keys, ring caches)

`rf_attention` kept every score of a query in LDS, so 16384 keys was the limit, and a batch
read each key once per token. It now splits the keys into chunks of 256 at fixed positions:
workgroup (KV head g, chunk s) reads its keys once for every query of the batch that uses
head g (3 query heads per token, up to 8 tokens), and the last workgroup of head g to finish
adds the chunks up. The 40 window visits keep a ring of RF_WINDOW + RF_BATCH_MAX = 1032
rows instead of the whole context. `RF_ATTENTION_MAX_KEYS` is now 1 << 20.

## Result

`bench_forward --context C` (`rf_forward_seek`: the caches hold whatever they hold, the cost
is the same), ms per batch:

| context | before: 1 token | before: batch of 8 | now: 1 token | now: batch of 8 |
|---|---|---|---|---|
| 64 (`--position`) | 20.5 | 55.5 | 20.5 | 55.5 |
| 1024 | 27.7 | 67.6 | 21.1 | 58.7 |
| 4096 | 34.1 | 82.0 | 21.8 | 60.6 |
| 8192 | 42.3 | 133.8 | 22.6 | 61.5 |
| 16000 | (limit) | | 24.3 | 65.3 |
| 32768 | | | 27.6 | 71.9 |
| 65536 | | | 34.3 | 84.4 |
| 131072 | | | 47.7 | 111.1 |
| 262144 | | | 74.4 | 163.4 |
| 524288 | | | 127.3 | 266.4 |

From 128K to 512K a token costs 0.20 us more per key: the 8 global visits read 32 KiB of
K/V per key, so ~160 GB/s. A batch of 4 costs ~10% more attention than one token at 128K
(3.7 against 3.3 ms per global visit): the keys are read once.

## How it works

- **Chunks at fixed positions.** Chunk c holds keys 256c..256c+255. A query's chunks, the
  sums inside a chunk (a thread per key for the logits, a wave per query for max and sum,
  then thread (part, pair) for the values over keys j = part mod 4 and a fixed tree over
  the 4 parts) and the order of the combine do not depend on the batch, so a token gets
  the bits it gets alone (`test_batch`, `test_forward_batch`).
- **The combine.** Each chunk leaves (sum of e v, m, l) per query, padded to 132 floats.
  The last workgroup of head g (an atomic counter per head, reset by that workgroup) takes
  the largest m with a wave per query, then thread (slice, 4 dims) adds the chunks whose
  absolute index is slice mod 8, in order, a token's 3 heads together, then the 8 slices
  after the sink in order. Chunks a query does not see (l = 0) are left out.
- **One chunk**: one workgroup per KV head is too little; then the grid also goes over
  tokens, each workgroup acting as a batch of one (its args shifted by the token).
- **Rings.** A window visit's token at position p lives in row p mod 1032. The ring holds
  the window and a batch, so no batch overwrites a key an earlier token in it still sees.
  `test_forward_batch` checks that rings give the bits of full caches across the wrap
  (`full_window_caches` keeps the old layout for that test).

## Kernel tuning (rocprofv3, us per call)

| change | window visit at 1K, batch 1 | global at 128K, batch 1 | global at 128K, batch 8 |
|---|---|---|---|
| first version | 65.8 | 4588 | |
| combine across the workgroup (was one thread per dimension walking 513 chunks) | 65.8 | 4298 | 10664 |
| values 2 dims a thread, 4-byte loads, rows of unused keys read anyway and zeroed | 29.4 | 3319 | 16280 |
| unroll by batch size (T = 5..8 had spilled to scratch) | 29.5 | 3314 | 6844 |

The combine was ~0.8 ms per global visit at 128K: one workgroup's dependent loads over
513 partials. The value loop read 2 bytes per thread per key behind a branch on `used`, so
the loads could not be hoisted; reading the newest key's row for an unused key and
selecting zero lets them go in flight together.

## Things that went wrong

- The newest key of a batch is n_keys + T - 2, not - 1. Reading one row past it faulted
  only when the context was exactly full, in the last slot (`bad_batches_are_refused`).
  `hipMalloc` rounds sizes up, so the kernel tests could not see it.
- 16 loads in flight with 2 x 24 sums spilled T = 5..8 to scratch; the release build's
  `no_scratch` check would have caught it in the gate, the timing caught it first (16.3 ms
  for a batch of 8).
- Splitting by token at up to 5 chunks was slower than not splitting (40 workgroups
  already), so only a single chunk splits.

## The drafter past 16K keys

`rf_draft_attention` ran one workgroup per (query head, token) over every key, with a 16384
key limit. It now splits the keys into RF_DRAFT_SPLIT = 2048 per workgroup (grid z), each
leaving (sum of e v, m, l), and a second kernel adds the splits up. The drafter only
proposes tokens, so it need not give batch-independent bits. `bench_forward --draft FILE`
times a block of 7 drafts (p_min 0) at the bench's position:

| context | drafter block of 7 | target batch of 8 |
|---|---|---|
| 1024 | 9.9 ms | 58.9 ms |
| 16000 | 12.8 ms | 64.7 ms |
| 65536 | 21.9 ms | 85.2 ms |
| 131072 | 35.1 ms | 110.1 ms |

Its global layer still reads every key once per (head, token) workgroup, 24 x 8 times a
block; the target's kernel reads them once per KV head. That is the ~25 ms at 128K.

Then the target's way: a workgroup per (KV head, slice of the keys) takes all 3 x tokens
queries of that head (up to RF_DRAFT_MAX_QUERIES = 24, templated as 3, 6, 12 or 24): a
thread per key computes every query's logit from one read of the key, a wave per query
keeps the running max and sum, and a thread per (part of 4, pair of dimensions) adds up
the values, 4 bytes of each row a thread. Slices are whole chunks of 256 keys, at most 32
of them, so at short context there are fewer, smaller workgroups; the combine is unchanged.

| context | drafter block of 7, before | after |
|---|---|---|
| 1024 | 9.9 ms | 8.9 ms |
| 16000 | 12.8 ms | 9.5 ms |
| 65536 | 21.9 ms | 11.2 ms |
| 131072 | 35.1 ms | 14.0 ms |

Acceptance on the spec test's prompt is unchanged (37 of 70 drafts at 7 a round).

## Values loaded with the keys (2026-12-05)

Temporary `wall_clock64()` stamps per workgroup (thread 0, at each phase boundary of the last
`attention_kernel<1>` of a decode token) gave, in µs per workgroup:

| keys | groups | q load | logits | softmax | values | reduce | combine (last group) |
|---|---|---|---|---|---|---|---|
| 200 | 8 | 0.9 | 4.5 | 1.2 | 6.0 | 0.5 | 3.0 |
| 1100 | 40 | 0.9 | 11.9 | 1.0 | 9.6 | 0.7 | 3.0 |
| 4000 | 128 | 1.7 | 58.8 | 1.3 | 16.4 | 1.1 | 4.2 |

The values' loads depend only on positions (two-tier aside), yet waited for the logits and the
softmax. Now, for one token without two-tier and with at least 128 workgroups
(`attention_kernel<1, true>`), each thread loads its 64 values' 4 bytes right after the
first barrier, and the bias row of its key (float4s, before the key) likewise; a ring row
steps from the chunk's first instead of a division per key. Same arithmetic and order, so
the same bits (`test_batch` has two 16K-key cases where the token alone takes this path and
the batch does not; a mutation of only this path fails them).

Decode, ms a token (bench_forward n = 1, two runs each):

| keys | 200 | 2700 | 4000 | 10000 | 30000 | 60000 | 131072 |
|---|---|---|---|---|---|---|---|
| before | 19.2 | 20.1 | 20.5 | 21.6 | 25.7 | 31.6 | 45.8 |
| after | 19.2 | 20.1 | 20.4 | 21.5 | 24.9 | 29.9 | 42.0 |

What did not work:

- **The same with fewer workgroups.** At 8-40 workgroups (short context) every variant was
  slower: issued before the first barrier the values made the wait for q wait for them too
  (vmcnt counts in order: the load phase 0.9 → 5.5 µs); after it, the phase 3 that no
  longer loaded still took ~5 µs, its ISA well pipelined, so those workgroups wait on memory
  latency chains, not on any one phase. Threshold: a loss at 88 workgroups, a gain from 128.
- **For two tokens** (`<2, true>`): 32.4 → 33.4 ms at 30K (256 VGPRs, twice the waits).
- **Keeping the bias rows or the ring step in the other instantiations**: `<1>` went from 101
  to 119 VGPRs and ~1.2 µs slower a call, `<2>` to 256 VGPRs. They stay as they were.
- **All 64 value loads in flight in phase 3** (unroll 64): scratch, and 18.8 µs a phase.
- **The bias loop unrolled to 32 scalar loads**: slower (6.3 against 4.5 µs). The loop hits
  L0 after its first load; 32 scattered loads at once miss together.

## Next

- Short context: a decode call is ~16 µs for 8 workgroups, a chain of round trips (q, keys,
  softmax, values, partial, the last group's combine). More workgroups a head would need
  smaller chunks, which change the bits and lengthen the combine at long context.
- JetBrains' two-tier KV, to read ~1/8 of the 32 KiB per key per step.
- Prefill is ~140 tok/s: a 128K prompt takes 15 minutes.

*Since:* the two-tier cache is in, opt-in ([entry](2026-12-04-two-tier-kv.md)), and prefill
runs at ~1740 tok/s ([entry](2026-12-04-prefill.md)). The first item is open
([backlog](backlog.md)).

## The kernels in named phases (2026-12-06)

`attention_kernel` (216 lines) and `sparse_attention_kernel` (251) split into their phases:
`batch_slice`, `load_inputs`, `load_early_values`, `chunk_logits` (with `seen_by`,
`relative_bias`), `chunk_softmax`, `chunk_values`, `add_parts`, `last_of_head` and the combine's
`combine_max`/`combine_out`; the two-tier kernel's `list_taken`, `entry_logits`, `range_max_of`.
Shared: `query_head` (the index written out 8 times before), `partial_of`, `key_dots` (the f16
key against every query, in both kernels) and `add_parts` (the (0 + 2) + (1 + 3) reduction, in
both). The kernels are 69 and 134 lines. Under `-ffp-contract=on` a function boundary cannot
change a rounding (the old note that the phases had to stay in one piece was from `fast`).

What it cost to keep the speed, measured on the assembly and rocprofv3:
- The register allocator is at its edge: batches of 3-5 tokens used 192-244 of 256 VGPRs, and
  the first split spilled 12-88 bytes to scratch there (`kernels.no_scratch` forbids it).
  Bisected: the query loads through `query_head` (the same arithmetic) or with the sinks first,
  and the final add of the parts inside `add_parts`, each tipped it. `load_inputs` keeps the
  index written out and the old order, and the parts' last add is made as the partial is
  written. Every kernel now has its old VGPRs (one fewer in one), LDS, and no scratch.
- The two-tier step 3 as a function (`add_round`) took ~5% longer (sparse<1> 65.1 -> 68.6 and
  73.1 us at 32K, the old 65.1 and 65.3); force-inlining or passing its loop invariants in did
  not help. It stays inline (65.5-66.0 us), under a complexity NOLINT.
- Exact attention with the early value loads got faster (attention_kernel<1, true> at 64K
  1675 -> 1508 us; one token 33.5-33.7 -> 32.3 ms). Batches at 32K the same within 1-2%; the
  tier's fidelity the same to the printed digits. `test_batch`, `test_tier`, the golden tests
  and `test_forward_long` pass.

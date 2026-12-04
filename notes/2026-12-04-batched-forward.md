# 2026-12-04 — Batched forward pass: 8 tokens for 2.6× the cost of one

Branch `expert-matvec`, after the [launch-fusion entry](2026-12-04-launch-fusion.md). Speculative
decoding needs the target model to check n drafted tokens in one pass, at much less than n
times the cost of one token. This entry builds that pass: `rf_forward_batch` takes up to
`RF_BATCH_MAX` = 8 tokens at consecutive positions, and `rf_forward_rewind` drops the tail of
a batch that the check rejected.

## The rule: a batch gives the same bits as one token at a time

Every kernel does each token's arithmetic exactly as it would alone: same sums, same order,
same roundings. Only the weight reads are shared. So:

- a prompt can go in as batches without changing a single logit;
- a speculative check accepts exactly the tokens plain greedy decoding would produce, and
  its output is the same text;
- each batched kernel is tested against itself on one token, bit for bit
  (`tests/gpu/test_batch.c`, 12 tests), and the whole pass against one token at a time
  (`tests/model/test_forward_batch.c`, f32 and llama rounding, batch sizes 1–8 in mixed
  orders).

The layout is token-major: the residual stream of a batch is n × 2304. A depth mix's column j
of token t is at `out + (t*columns + j)*2304`, so the consumers get strided views
(`struct view` in `rf_forward.c`), not copies.

## What changed per kernel

| Kernel | How it batches |
|---|---|
| Q4_K segments (all dense projections of a visit) | `T` = 1..8 template: one weight load, T dot products. T = 1 keeps the old unrolled loop |
| Q6_K output | the same, T = 1..8 |
| depth mix (+ norm) | token on `blockIdx.y` |
| loop controller | down loads its 4 rows once, loops over tokens; up loops over tokens |
| short convolutions | each channel steps through the tokens in order, updating its history; writes a backup of the history and the inputs for rollback |
| attention prep | one wave per token for the clips; the convs step through tokens |
| attention | query t on `blockIdx.y`, sees `n_keys + t` keys (causal within the batch) |
| router (matvec + top-k + scale) | every token's logits, then the last workgroup routes all tokens and groups the picks |
| MoE, n ≥ 2 | grouped: each distinct expert is read once for all the picks of it (below) |
| argmax | two stages, 64 chunks a row, then one pick per row; logits stay on the GPU |

### Grouped experts

Consecutive tokens of real text share experts. Measured on greedy decode (a scratch tool
counting the router's picks):

| tokens n | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|
| distinct experts / 8n picks | 76% | 65% | 57% | 52% | 47% | 44% | 41% |

So for n ≥ 2 the router's last workgroup builds `rf_moe_groups`: the distinct experts in
order of first pick, each with a 64-bit mask of its picks. Gate+up (SITU) takes one expert per
workgroup and up to 4 of its picks at a time; the down projection writes each pick's 2304
row sums separately, and `rf_moe_weighted_sum` adds a token's 8 in pick order with the same
multiply-then-add roundings as the one-token kernel (contraction off). n = 1 keeps the tuned
one-token kernels.

### Rollback

`rf_forward_rewind(f, keep)` moves the position back to just after the kept tokens. The KV
rows past them stay and are overwritten later. The convolution histories cannot be
recomputed, so every conv of a batch of n ≥ 2 also writes `[h0, h1, h2, x0 .. x_{n-1}]` per
channel (`RF_CONV_BACKUP` = 11 floats), and `rf_conv_rollback` sets the history to the last
three of `[h0, h1, h2, x0 .. x_{keep-1}]`. Single tokens skip the backup (0.2 ms a token)
and cannot be rewound, which the speculative loop does not need.

The forward pass can also keep the drafter's target features: the inputs of chosen visits
(`feature_visits`, default the drafter's 5, 23, 41 and the final norm), copied out per token
as the batch passes them (`rf_forward_features`).

## Cost

`bench_forward` (new): greedy continuation of the golden prompt to position 64, then 20
batches of the next n real tokens, rewound between them. Release build, 2026-12-04.

| n | ms per batch | ms per token | × one token |
|---|---|---|---|
| 1 | 20.09 | 20.09 | 1.00 |
| 2 | 26.96 | 13.48 | 1.34 |
| 3 | 32.26 | 10.75 | 1.61 |
| 4 | 36.85 | 9.21 | 1.83 |
| 5 | 41.27 | 8.25 | 2.05 |
| 6 | 44.32 | 7.39 | 2.21 |
| 7 | 48.68 | 6.95 | 2.42 |
| 8 | 53.02 | 6.63 | 2.64 |

Profile of n = 4 (rocprofv3, per batch, 37.6 ms span, 916 launches):

| Kernel | ms | Note |
|---|---|---|
| grouped SITU gate+up | 12.10 | 252 µs a visit |
| grouped down | 9.36 | 195 µs a visit |
| Q4_K segments | 4.73 | |
| Q6_K output | 2.32 | 4 tokens of 200k logits |
| loop controller | 2.30 | down 14 µs, up 10 µs a call |
| router | 1.28 | routes the 4 tokens one after another |
| everything else | 2.8 | |

The experts are ~60% of the batch, as of a token. At n = 4 the distinct experts are ~57% of
the picks, so the grouped kernels read ~2.3× one token's expert bytes and take ~2.2× its
time: they are still bandwidth-bound. *(A guess: the dense Q4_K and Q6_K kernels at n = 8
start to be compute-bound; not profiled.)*

What it means for speculation *(estimate, not measured)*: with a drafter whose tokens are
accepted at rate a, checking n drafted tokens is a batch of n + 1 (the last accepted token and
the drafts) and yields 1 + a + … + a^n tokens on average. At a = 0.7 and n = 4 that is 2.8
tokens for 2.05× a token plus the drafter's time: ~1.3× faster decode. Higher acceptance or a
cheaper batch moves it most.

## Things that went wrong

- **Decode got 7% slower (19.62 → 21.05 ms) with no batch at all.** Three causes, found by
  bisecting against a worktree of the last commit:
  1. `attention_prep` read `a.tau[t]` with a variable t, which put its whole argument struct
     in scratch: ~200 B per thread written to DRAM every launch. Its own time barely moved,
     but the MoE kernels after it ran 8–10% slower; the GPU drew 114 W against 106 W.
     `rocprofv3 --pmc GL2C_MC_WRREQ_sum` showed the writes. Fixed with a select over
     constant indexes (`tau_of`). Now `kernels.no_scratch` fails the build's tests if any
     kernel uses scratch.
  2. The one-token Q4_K segments loop lost its `#pragma unroll 3` when the pragma's count
     became a template expression. Fixed with an `if constexpr (T == 1)` branch.
  3. The conv backups cost 0.2 ms a token; now only for n ≥ 2.
  Decode is back to 19.8 ms (50.5 tok/s). Ruled out on the way: clocks, the arena's size,
  allocation order, the router, the MoE entry points.
- **The 8-token Q4_K kernel spilled 80 B to scratch** (256 VGPRs): the compiler hoisted all
  eight tokens' input loads above the first dot product. A `__builtin_amdgcn_sched_barrier`
  after every fourth token brought it to 182 VGPRs and no scratch; n = 8 went 56.9 → 53.0 ms.
- **The first argmax** was one workgroup per row over 200k logits: 141 µs. Two stages
  (64 chunks a row, then a final pick) brought it under the profile's 15 µs cut-off.
- **llama rounding with grouped experts** overran the per-token arena (4M floats); 6M now.
- **Refactoring for clang-tidy's complexity limit broke bit-equality.** Moving the batched
  Q4_K kernel's token loop into an inlined helper changed which multiply-add
  `-ffp-contract=fast` fused, and token 1 of a batch stopped matching the one-token kernel.
  That kernel keeps its shape (with a NOLINT saying why); the grouped MoE kernels' helpers
  kept their bits and stay.

## The CLI

`rifosh generate` feeds the prompt in batches of 8 and decodes with the GPU argmax, so the
200k logits no longer come back to the host each token. Same text as before. A prompt token
now costs 6.6 ms in a batch of 8 against 20 ms alone; the batch kernels are still the decode
kernels, and a real prefill path would need compute-bound ones.

## Next

The DSpark drafter (LEARNINGS 2.6): load the dflash GGUF, inject the target features, the
3-layer draft pass and Markov head, then the speculative loop on `rf_forward_batch` and
`rf_forward_rewind`.

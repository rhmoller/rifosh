# A faster sampler, and the context's tokens among the drafter's picks (2026-12-18)

After the [expert kernels](2026-12-18-nemochonk-expert-kernels.md) I took NemoChonk's decode
apart again to see what is left. A plain token is near the bus now. The two largest gains
left were outside the forward pass: the host sampler, and tokens the drafter could never
pick.

## Where a plain token goes

Timed with GPU events around each part of `rf_nemochonk_forward.c`, a scratch build, not
committed (release, 2026-12-18, short context, `round_time` from the
[batch-experts](2026-12-18-nemochonk-batch-experts.md) entry). The events add ~1.2 ms: 30.4
ms a token timed, 29.1 without. Bytes are the weights each part reads, counted from the
loaded model's tensors. "Lost" is the part's time minus its bytes at 220 GB/s.

| Part | ms | MB | GB/s | Lost, ms |
|---|---|---|---|---|
| GDP's products (32 layers) | 8.81 | 1935 | 220 | 0 |
| Routed experts | 5.06 | 935 | 185 | 0.8 |
| Shared expert (up, relu^2, down) | 4.30 | 749 | 174 | 0.9 |
| Output | 3.75 | 856 | 228 | 0 |
| Router (F32) and routing | 1.25 + 0.42 | 176 | 141 | 0.85 |
| Dense FFN (4 layers) | 1.53 | 321 | 210 | 0.1 |
| MQA (8 layers) | 1.36 | 227 | 167 | 0.3 |
| Latent down and up, the add | 1.04 | 140 | 135 | 0.4 |
| GDP's out projection | 0.92 | 160 | 174 | 0.2 |
| Streams, norms, embedding, conv, delta | 1.9 | - | - | most of it launch gaps |

~5.5 GB a token is ~25 ms at 220 GB/s (40 tok/s), so ~4 ms is left, spread over parts worth
1-3% each. A batch of 4 (41.0 ms) adds 7.7 ms of experts, which read their distinct
experts at ~190 GB/s, and 0.8 ms of router, which runs once a token.

Through the server (`rifosh serve --context 8192 --slots 1`, 3 requests each of 400 tokens
at most, `reasoning_effort` low, a C function for code and a lighthouse story for prose),
plain decode was 34.4 tok/s greedy and 32.8 sampled at temperature 0.7 or 1.0. Sampling cost
1.4 ms a token.

## The sampler

`rf_sample` took 1.22 ms a draw over NemoChonk's 262144 tokens at temperature 0.7 or 1
without filters (scratch timer over 200 draws, logits normal with sd 2.5 and three
peaks, release flags). Its parts: libm's `exp` in double, one a token, 0.94 ms. Gathering
every token into `cand` 0.085 ms. The serial sums the rest.

- `exp_nonpositive`: e^x for x <= 0, as every weight is. It is 2^k times a Taylor series to
  r^13, in plain C with no call or branch, so loops of it vectorize. It is within an ulp of
  libm's `exp` over [-708, 0] (checked against libm on 262144 points). It gives 0 below -708,
  where libm's is subnormal or 0, and NaN for NaN. 0.094 ms over the vocabulary instead of
  0.94.
- With no filter, the draw no longer gathers candidates. It weighs every logit where it is
  (a NaN 0), sums them in 16 running sums, and searches in order. With min-p alone it still
  gathers, since it then weighs only the few it keeps: weighing all of them made min-p
  0.058 to 0.159 ms, so that was left out.

A draw, same scratch timer, before and after. The same draws on the same logits:

| Filters | Before, ms | After, ms |
|---|---|---|
| temperature 0.7 | 1.194 | 0.161 |
| temperature 1.0 | 1.185 | 0.160 |
| top-p 0.95 | 0.847 | 0.362 |
| top-k 40 | 0.201 | 0.182 |
| top-k 20, top-p 0.8 | 0.199 | 0.178 |
| min-p 0.05 | 0.058 | 0.059 |

The draws are no longer bit for bit what libm's `exp` and a serial sum gave. They differ only
where a draw lands within the sums' rounding of a boundary. `test_sample`'s full-sort
reference, which uses libm's `exp`, still agrees on at least 199 of 200 draws for every
setting, and now also at temperature 0.02, where most weights underflow. A new test checks
that NaN and minus-infinity logits are never drawn. A NaN at index 0 is not covered: argmax
takes it for the max, as before.

Through the server, the same requests (tok/s, mean of 3):

| Temperature | Plain before | Plain after | Drafted before | Drafted after |
|---|---|---|---|---|
| 0, code / story | 34.4 / 34.4 | 34.5 / 34.5 | 59.7 / 40.4 | 60.1 / 40.5 |
| 0.7, code / story | 32.9 / 32.8 | 34.2 / 34.1 | 50.0 / 38.5 | 55.4 / 40.9 |
| 1.0, code / story | 32.8 / 32.7 | 34.1 / 34.1 | 49.3 / 37.5 | 54.5 / 39.8 |

Sampled plain decode is now within 0.4 tok/s of greedy. A drafted round samples each row of
its batch, so it gained more. Sampled runs each give other text, so their drafted numbers
vary (temperature 1.0 code after: 58.9, 53.1, 51.4). Qwen4 and Inkling share the sampler;
they were not measured again.

## The context's tokens among the drafter's picks

The drafter picks from the output's first 32768 rows (`RF_NEMOCHONK_SPEC_VOCAB`, the
[drafter](2026-12-18-nemochonk-drafter.md) entry's sweep). Of the 256 tokens that
`rifosh generate` gave for each of the drafter entry's three prompts, 14% (code), 18.3%
(prose) and 19.5% (chat) are past 32768. Of those, 39%, 62% and 40% were already in the
prompt or the output before them.

Now the forward pass keeps a copy of the output's rows for the context's tokens past
`draft_vocab`, up to `draft_context` of them (`RF_NEMOCHONK_SPEC_CONTEXT`, 8192: 26 MiB).
Each new id gets its row copied on the device as the model takes it, until a reset. The draft
step computes them in the same launch as the 32768 rows (`products`, one
`rf_matvec_q8_0_segments`), and `rf_top_prob` runs over both. Each row's logit has the same
bits it had alone, so a draft is the whole vocabulary's pick whenever that pick is in the
set: `drafts_come_from_the_context_too` checks this against a drafter with every row. It
fails if the id mapping is dropped (tried). Without context rows the draft step runs the
code it ran before.

`rifosh generate -f PROMPT -n 256 --context 4096 --draft MTP` (3 drafts, p_min 0.5), the
drafter entry's three prompts, two runs each, binaries built with 0 and 8192 context rows
(release, 2026-12-18):

| | code | prose | chat |
|---|---|---|---|
| 0 rows, tok/s | 56.83, 57.90 | 53.93, 54.87 | 45.61, 45.99 |
| 8192 rows, tok/s | 60.93, 62.09 | 58.21, 58.30 | 45.34, 45.31 |
| 0 rows, drafts kept | 146 of 231, 2.34 a pass | 137 of 233, 2.16 | 99 of 183, 1.63 |
| 8192 rows, drafts kept | 154 of 220, 2.52 a pass | 146 of 236, 2.34 | 92 of 161, 1.56 |

Each run's text was the plain run's. Chat lost 1.5%: 43 of its 163 rounds went without a
draft, where there were 24 of 156. The extra rows take some of the drafter's probability,
so its first pick falls under p_min more often (guess: not checked pick by pick).

A 15893-token prompt (`src/rf_nemochonk_forward.c` and a question; `--context 32768`,
64 tokens): prefill 841.4 and 842.1 tok/s with 0 rows, 842.3 and 842.2 with 8192. Decode
43.6 and 43.9 tok/s, then 46.8 and 46.8.

Through the server, drafted, the same requests as above (both changes against the sampler
alone): greedy code 60.1 to 62.0 and story 40.5 to 42.7; temperature 0.7 code 55.4 to 57.7
and story 40.9 to 40.9; temperature 1.0 code 54.5 to 54.5 and story 39.8 to 40.5.

## Open

- Chat's first draft falls under p_min more often with the context rows. A p_min for the
  short rows alone, or a lower one, was not tried.
- The rows of a conversation stay until a reset. A server that restores a snapshot keeps
  rows of tokens that are gone. They cost nothing but room (8192 at most), so this was left.
- Left in the forward pass, by the table above: the shared expert at 174 GB/s (~0.9 ms), the
  F32 router at 141 GB/s and once a token in a batch (~0.45 ms a token, ~0.8 a round of 4),
  the latent products (~0.4), and decode attention at ~100 GB/s past 16K.
- top-p alone still takes 0.36 ms: its mass by bucket is a serial loop over the vocabulary.

# A reply fails where a long context is shorter: the drafter's partials (2026-12-11)

Reported from pi against `rifosh serve` (Qwen4 and Inkling, 131072 tokens, 2 slots, `main` at
b4fa21f): `Error: the forward pass failed`, in the middle of an Inkling reply. Branch
`draft-partials`.

## What failed

pi's session file gives each request's usage. The reply that failed came after a prompt of
about 38.9K tokens and stopped about 600 tokens in (2261 characters streamed, 43.8 s). The
earlier replies had ended at 9208, 9472, ... 31388, 35324, 36880, 37409 and 38086 tokens.

The server's log was in a terminal this session could not read, so the failure was made
again: `rifosh serve inkling --port 8099 --slots 1` (release, the binary of 19:37, before the
fix), a chat prompt of 7714 tokens (README.md and LEARNINGS.md, cut) and `max_tokens` 700.
Its log:

    rifosh: rf_inkling_draft_attention(&a, d->stream) failed: invalid argument
    error 500 POST /v1/chat/completions: the forward pass failed
    chat: cache 0, 7714 prompt tokens (0 reused) in 5.05 s, 217 generated in 3.46 s at 62.7
    tok/s (drafted), the forward pass failed

7714 + 217 = 7931: the block at position 7929, whose 8 tokens make 7937 keys.

## Why

`rf_inkling_draft_attention` splits its keys into slices, a workgroup each, which leave
partial sums in a buffer. A slice is the fewest whole chunks (256 keys) that make at most 32
slices. So the count of slices goes up and down with the keys:

| Keys | Chunks | Chunks a slice | Slices |
|---|---|---|---|
| 8192 | 32 | 1 | 32 |
| 8193 | 33 | 2 | 17 |
| 40000 | 157 | 5 | 32 |
| 131080 | 513 | 17 | 31 |

`rf_inkling_draft_create` sized the buffer with
`rf_inkling_draft_attention_partials(heads, 8, max_context + 8)`, which gave the slices of
exactly that many keys, though its header says "over up to `keys` keys". A context of 131072
got 31 slices. The launcher refuses a call whose slices do not fit, so every block that needed
32 was refused, and the server answered that the forward pass failed.

At 131072 tokens that is a block ending in 7937-8192, 15873-16384, 23809-24576, 31745-32768,
39681-40960 and so on: 34816 of the context's lengths, 27% (counted by a script over the two
formulas, not by running each). At 65536 it is 27648 lengths, at 32768 15360, at 4096 none.
Only the drafter's one global layer reads that many keys (the others read a window of 1025).

The conversation got to 38.9K without it because no reply had been in a stretch: they ended at
the positions above, and the nearest was 31707 of 31745. The prompt is injected, not drafted
on, so passing through a stretch in a prefill is fine.

Nothing was written out of bounds: the check that refused the call is what kept the kernel
from it.

## The fix

- `rf_inkling_draft_attention_partials` now gives what its header says: the most that any
  count of keys up to `keys` takes, a slice a chunk up to 32. For 131080 keys that is 32
  slices where it was 31: 8 x 24 x 130 floats more, 97.5 KiB a drafter (arithmetic).
- The launcher checks the buffer against the slices it is about to write, not against the
  size function.
- No kernel changed: `tools/kernel_code.sh /opt/rocm/lib/llvm/bin/clang++
  build/release/src/CMakeFiles/rifosh_gpu.dir/kernels/inkling_draft.hip.o`, 12 functions,
  the same hashes without the fix and with it (release, 2026-12-11).

Looked at for the same mistake: the target's `rf_inkling_attention_scratch` takes a chunk a
slice and only grows with the keys; no other kernel sizes a buffer from a count that can fall.

## Tests

Each was run without the fix first (`git stash push src/kernels/inkling_draft.hip`, release).

- `test_draft_ops`'s `attention_partials_fit_every_shorter_context`: partials for 131080 keys,
  then a launch at every whole count of chunks and one key over. Without the fix 272 of the
  1024 launches are refused.
- `attention_matches_reference` has two more cases against the CPU reference, 8192 and 40000
  keys with the partials of 131080.
- `test_spec`'s `a_block_drafts_at_every_length_of_a_long_context`: the real drafter at 131072
  tokens, a block at each of those lengths (`rf_inkling_draft_seek`). Without the fix 272
  fail, the first at position 7929. It takes 11.1 s alone, where a test that only loads the
  two files takes 2.1 s (`test_spec NAME`, release, the user's server holding 64 GiB
  meanwhile): about 9 s for the 1023 blocks.
- The server again, with the fix, the same request: `7714 prompt tokens (0 reused) in 4.98 s,
  700 generated in 12.79 s at 54.7 tok/s (drafted), length`.

## Also seen: Inkling has no snapshot at the reply

The three requests before the failure each reused 905 tokens of about 37K, where the twelve
before them had reused everything but one token. Each cost about 30 s of prefill (36396
tokens in 30.2 s with 108 generated; 36909 in 34.6 s with 272).

What is known:

- 905 tokens is the head snapshot, the tools. A request falls back to it when its prompt
  leaves the cache and there is no reply snapshot to go back to.
- An Inkling chat never has a reply snapshot. Its render puts `reply_start` at the end of the
  prompt (the model opens its turn itself), and `save_points` keeps a point only before the
  end. Seen on the test server: the same 7714-token prompt sent twice is prefilled twice (`cache
  0: starts over (it held 7714 tokens)`, 0 reused). Qwen4's goes back to its reply header.
- So an Inkling reply that comes back as other tokens than the model wrote costs the whole
  prompt again, where Qwen4's costs the reply.

What is not known: why those three replies came back as other tokens. Five tool calls sent
back to the test server, two of them the session's own commands (`... | grep -n "^- \["; echo
====; ...`), each reused all but one token. The tokens the model wrote are not in pi's file,
and the server does not log where a prompt leaves its cache.

## Open

- A reply snapshot for Inkling: one token before the end of the prompt would do (guess, not
  tried), since the server keeps a point only before the end.
- A log line for a prompt that leaves its cache: at which token, and both tokens there. It
  would have said why those three requests started over.
- `tests/model/test_server.py` has no reply past a few hundred tokens of context. The failure
  needed 7937.

# The review's bugs, one by one (2026-12-11)

The [architecture review](2026-12-11-architecture-review.md) lists bugs and hazards in its
section 4. This file takes each in turn: what the source says, the test that fails without the
fix, what was changed, and the claims that did not hold. Branch `review-bugs`, on `91cda27`.
The architecture rework is not started.

Each new test was run against the source without the fixes (`git stash push -- src`, the
`release` preset) to see it fail, then with them.

## Summary

| # | Claim | Holds | What was done |
|---|---|---|---|
| 1 | Inkling's `token_embd` is on the device, unused | yes | left in the file: 248.5 MiB less on the device |
| 1 | DSpark's BF16 `markov_w2` stays on the device | yes | on the device only while it is quantized |
| 2 | The engine's reset leaves Inkling's drafter | yes | reset too |
| 3 | A client's text can spell control tokens | yes | a chat's text is marked, and is never parsed for them |
| 4 | The loop controllers' type check is dead in pass 1 | yes | checked in both passes |
| 4 | DSpark reads `output.weight` as Q6_K unchecked | yes | checked where the drafter is made |
| 5 | Inkling has no most drafts a round | yes | 7 |
| 6 | Qwen4's rewind can move forward; a save keeps it | yes | both closed |
| 7 | `*made = 0` before the null check | yes | checked first |
| 7 | Loaders write a null `error` | two of four | `rf_model_load`, `rf_qwen4_load` |
| 7 | A prefill of nothing returns true | yes | refused |
| 7 | `qwen4_hc.hip:99` rounds twice | not in the shipped code | none |
| 7 | `draft.hip:295` makes NaN of a masked chunk | no | none |
| 7 | Dead `zero_id`, a second vocabulary, stale comments | yes | removed, corrected |
| 7 | `static char name[96]` is not reentrant | yes, and documented | none |

## 1. Weights on the device that only the host reads

`rf_model.c` read `token_embd.weight` on the host (a row a token) and its header said so, but
never named it in `l->host[]`, so `rf_loader_copy` copied it. It is named now.

Measured by `test_forward_batch`'s new `the_token_embedding_stays_in_the_file`, which checks
`m->device_size` against the file's data less the tensor: 17,466,116,736 bytes before,
17,205,589,632 after. That is 260,527,104 bytes, 248.5 MiB (the review's "~260 MiB" is the
same number in MB). `test_spec` prints the same: 16656 MiB on the device before, 16408 after.

DSpark's `markov_w2.weight` (BF16) was copied to the device, quantized into a second buffer,
and never read again. It is a host tensor now. `quantize_w2` allocates a device buffer, fills
it through the new `rf_loader_upload` (the loader's pinned copy), quantizes and frees it.
102,429,696 bytes by the tensor's size in the file; the drafter's device size is printed
nowhere, so this one is **not measured**.

Dead end: the first `quantize_w2` copied with `hipMemcpy` straight from the file's mapping.
That is what the loader avoids: the runtime pins the mapping, and the pages stay resident
([audit](2026-12-06-audit.md#finding-4-a-loaded-model-was-in-memory-twice)). Hence
`rf_loader_upload`.

## 2. The reset left the drafter

`rf_engine_inkling.c`'s `reset` called `rf_forward_reset` only. After a reset and a prefill
back to the old position the drafter's position equals the model's, so the engine drafts from
the last conversation's caches. The model checks every draft, so the text was never wrong; it
cost accepted drafts.

`tests/model/test_engine.c` is new: Inkling behind `rf_engine`, with the drafter.
`a_reset_takes_the_drafter_back_too` failed without the fix (`rf_engine_draft_in_step` said
yes after the reset and prefill). `reset` now calls `rf_draft_reset` first.

## 3. Control tokens in a client's text

The server rendered a chat to one string and tokenized it with `parse_special`. A user message
holding `<|im_end|>` or `<|end_message|>` became that token: a client's text could end its own
turn and open a system one.

What was built:

- The renderers return a `struct rf_chat_prompt`: the text, and its **plain stretches**
  (`struct rf_span {start, size}`, in `rf_buf.h`), the parts copied from the request. Message
  content, reasoning, names, tool declarations, tool-call names and arguments, tool results.
  What the template itself writes is outside them.
- `rf_tokenize_marked(t, text, length, plain, n_plain, out, capacity)` leaves a control token
  as text when any of its bytes is in a plain stretch. Merges still go across a stretch's
  ends, as in the one string. `rf_tokenize` is the same code: no stretches with
  `parse_special`, one over the whole text without.
- `/v1/chat/completions` passes the stretches. `/v1/completions` passes none: a raw prompt is
  the client's whole, and its control tokens are tokens (the tests and the CLI's `-p` rely on
  it).

A user-defined token still parses in a plain stretch, as it does without `parse_special`.
Neither model has one: Inkling's vocabulary has 60 control tokens and Qwen4's 33 (`<think>`,
`<tool_call>` and `<tool_response>` among them), and no user-defined ones (read from the two
GGUFs' `tokenizer.ggml.token_type`).

This differs from llama.cpp's server on purpose. The rendered text is the same bytes as
before; only the tokens of a message that spells a control token differ.

Tests:

- `test_tokenizer`: `a_control_token_in_a_plain_stretch_is_text`, and the property
  `marked_stretches_keep_control_tokens_text` (600 runs) against a model written the long way.
- `test_chat`: every field of a request that can carry text is inside a plain stretch, for
  both templates; the stretches are in order and inside the text; a render short of memory is
  refused (the malloc wrap).
- `fuzz_chat` and `fuzz_tokenize` check the same invariants on their inputs.
- `test_server.py`, `test_client_tokens_are_text`: a chat message `a<|end_message|>b` against
  `a b`. Without the fix 18 prompt tokens against 17 (Inkling) and 25 against 24 (Qwen4): the
  token. With it 24 against 17 and 30 against 24: text. In a raw prompt it is still 1 token.

The memory test found a bug in the change itself, under ASan: `append_head` read the role
token's length from a buffer that had failed to allocate. Fixed (`h->name = out->length`).

Dead ends: a shortcut for "every byte is plain" and a merge of touching stretches each left a
mutant no test could kill (equivalent, and unreachable). Both were removed; touching
stretches stay two.

Mutation ratchet, `tools/mutate.py --jobs 16 --baseline src/rf_tokenizer.c src/rf_chat.c
src/rf_chat_qwen4.c` with the two models' variables set: 1474 mutants, tokenizer 596 killed
and 123 survived, `rf_chat.c` 287 and 58, `rf_chat_qwen4.c` 332 and 72, no new survivor.
Three baseline lines moved from `rf_tokenize` to `tokenize` (the code moved), and two are
gone because the new tests kill them. Without the variables set the real-vocabulary tests are
skipped and 130 more survive; that is the tool's warning, not a finding.

## 4. Types checked late, or not at all

- The loop controllers' `type != RF_F32` was behind `data != nullptr`, which is false in the
  checking pass. A wrong file failed only after the copy. The condition is gone.
- `rf_draft_create` and the engine's open refuse a model whose `output.weight` is not Q6_K
  ("the drafter reads the model's output.weight as q6_K").

**Not tested**: both need a model file of another type, and there is none. Read only.
*Since:* [tested](#later-the-three-fixes-without-a-test-2026-12-11).

## 5. The most drafts a round

Inkling's family left `n_draft_max` 0, so the engine's cut never ran and a request for more
than 7 failed in `rf_spec_run`. It is `RF_DRAFT_BLOCK - 1` now.
`drafts_a_round_are_cut_to_the_familys_most` asks for 100 and failed without the fix.

## 6. Qwen4's rewind

`rf_qwen4_forward_rewind` checked `keep <= last_n` and never lowered `last_n`, so a rewind to
2 and then to 5 moved the position forward. It sets `last_n = keep`. `rf_qwen4_forward_save`
now clears `rewindable`: a snapshot ends the rewinding.

`test_qwen4_golden`'s new checks failed without the fix (position 5, not 2).
`a_snapshot_ends_the_rewinding` in `test_qwen4_spec` was **not seen failing**: without the
fixes that binary dies first, in the null-pointer test of 7. The speculative loop rewinds once
a batch, so nothing reached either hole.

## 7. Contracts and leftovers

- `rf_qwen4_forward_draft` wrote `*made` before checking it. Without the fix the new test
  segfaults (exit 139). It checks `drafts` and `made` first.
- `rf_model_load` and `rf_qwen4_load` promise "error (if not null)" and wrote "out of memory"
  with `snprintf`. They go through `rf_loader_fail`. The other two the review names
  (`rf_draft.c`, `rf_qwen4_dflash.c`) promise no such thing in their headers and are left.
  **Not tested** (it needs `calloc` to fail in a model load).
  *Since:* [tested](#later-the-three-fixes-without-a-test-2026-12-11).
- `rf_engine_prefill` with no tokens returned true with nothing written to the logits. It
  returns false (`a_prefill_of_nothing_is_refused`).
- Removed: `rf_forward.c`'s `zero_id` device buffer, never read. `main.c`'s second
  `rf_vocab_load` in `generate`; it uses the engine's tokenizer's.
- Corrected: `rf_engine.h`, `rf_server.h` and the usage text said Inkling does not draft
  while sampling. It does.

### Claims that did not hold

- **`draft.hip:295`, `-inf - -inf`.** A chunk has `n = min(chunk, hi - start)` keys with
  `start < hi`, so at least one is valid and the maximum is finite. No change.
- **`qwen4_hc.hip:99`, a cast to `_Float16` without `half_bits_of`.** The risk is a
  `v_fma_mix*_f16` that rounds once where the reference rounds twice. The built kernel has
  none: 0 `v_fma_mix`, 12 `v_cvt_f16_f32` in `qwen4_hc` (disassembly of the `release`
  object, ROCm clang 22). Another compiler could choose otherwise, and the golden tests would
  say so. No change.
- **`static char name[96]` in `rf_model.c`.** True and written beside it; loading is one
  thread. No change.

## What was run

- `tools/check.sh` (the commit tier): every step passes, 380 s. On the way it found: the
  formatter; a shadowed name (cppcheck); two null paths in the new tests (gcc's analyzer);
  three missing includes, a test helper too long, and an array bound the analyzer could not
  follow in `rf_tokenize`'s wrapper (clang-tidy). The last went away with one static
  `tokenize` behind both public functions. No exception was added to any list.
- `tools/kernel_code.sh` on `build/release`'s kernel objects before the first change and
  after the last: the 269 lines are identical. No `.hip` file changed.
- `tests/model/test_server.py`: 0 failures, 70 s.
- **Not run**: `tools/check.sh full`, `tools/bench.sh`. Nothing here is meant to be faster.
  The tokenizer now looks a control token's bytes up in the stretches (a binary search a
  hit); its cost is not measured (guess: nothing, a chat prompt has a few dozen).

## Open questions and next steps

- ~~The Q6_K and F32 refusals and the two loaders' out-of-memory path have no test. A toy
  family's files (the review's phase 0) would give them one.~~ They have, below; the toy
  family was not the way (it does not reach the models' loaders).
- The drafter's device bytes are printed nowhere, so `markov_w2`'s 97.7 MiB is by the file.
- A tool's result and an earlier assistant turn are plain too. That is the safe side; whether
  a client wants to send a real control token inside a chat (nobody asked) is open.

## Later: the three fixes without a test (2026-12-11)

Branch `review-bug-tests`, on `e279f5f`. Release preset, 2026-12-11.

**A model file wrong in one tensor's type** (`tests/model/test_wrong_model.c`, labels model
and gpu, 5.0 s). There is no such file, so the test makes one from the real one: the head
(keys and tensor table) with one tensor's type changed and every offset after it moved to
where the tensor before now ends, which the parser asks for, over a data section that is a
hole. It is as long as the real file and takes the head's megabytes on disk. Its weights are
zeroes, enough for what is checked before a pass.

- `blk.6.loop_k_ctrl_gain.weight` as BF16: `rf_model_load` refuses with "loop controller 1 of
  layer 6 is bf16, not f32". **Not seen failing**: the code before the fix gave the same
  message, after the copy to the device. What the fix changed is when, and the test does not
  see that (a time limit would be a guess about the machine).
- `output.weight` as Q4_K: the engine with the drafter does not open, "the drafter reads the
  model's output.weight as q6_K"; without the drafter it opens. Without the two checks
  (`rf_engine_inkling.c`, `rf_draft_create`) the engine opened with the drafter and the test
  failed.

**The loaders without memory** (`tests/gpu/test_load_fails.c`, label gpu; needs neither a
model nor a GPU). The linker puts the test's `calloc` in place of the real one for this one
executable (`-Wl,--wrap=calloc`), and it refuses when told: the loaders' first allocation,
before the file is opened. `rf_model_load` and `rf_qwen4_load` return false with "out of
memory", and with a null `error` and a size they write nothing. With `rf_model_load`'s old
`snprintf` the test ends in a segmentation fault (exit 139).

`tools/check.sh` (commit) passes, 358 s; `test_load_fails` also under ASan. No kernel or
source of `src/` changed.

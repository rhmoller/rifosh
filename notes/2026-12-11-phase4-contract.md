# Phase 4: the whole contract, and a top that knows no model (2026-12-11)

The [architecture review](2026-12-11-architecture-review.md)'s phase 4. Branch
`phase2-ports-2`, after phase 3. This entry grows as the parts land.

## 1. The parts that know a model by name, made tables

- **Pre-tokenizers** (`rf_tokenizer.c`): the loader looks `tokenizer.ggml.pre` up in a table of
  names (`inkling2`, `gpt-4o`, `qwen4`, and `qwen35`, which the header named but the loader
  refused), and `tokenize_piece` calls the matcher of the table `matchers`, by enum. A model
  with a pre-tokenizer of its own adds a line to each. A test loads each name.
  **Not done**: joining `contraction` with `qwen35_contraction` and `match_at` with
  `qwen35_spaces`. They are ports of two regexes that match differently; a shared helper would
  have to keep both. `tokenizer.ggml.add_bos_token`: no model here has it; a field no code reads
  would be dead.
- **Chat formats** (`rf_chat*.c`): Inkling's template and output parser leave `rf_chat.c` for
  `rf_chat_inkling.c`, as Qwen4's are in `rf_chat_qwen4.c`. Each defines a `struct rf_chat_ops`
  (render, begin, token, finish); `rf_chat.c` holds them by `enum rf_chat_format` and keeps what
  both share (the plain stretches, UTF-8, the stream's calls, stop strings). Qwen4's three hooks
  leave the public `rf_chat.h`. `tests/surviving_mutants.txt` and `tools/mutate.py` follow the
  moved functions. **Not done**: a tagged union for `rf_chat_specials` and the stream's state:
  the fields carry their model's name already, and a union would change 47 uses for no change in
  behaviour.
- **Prompt injection** (review 1.5): already fixed before phase 4 (`rf_chat_prompt`'s plain
  stretches and `rf_tokenize_marked`); nothing to do.
- **Snapshot points** (`rf_server.c` `save_points`): the render now says where the request's
  first message begins (`head_end`) and where the turn the model answers in begins
  (`reply_start`), as byte offsets before a control token. The server tokenizes a chat prompt
  in three stretches at those offsets (the same tokens: each cut is before a control token,
  where the whole splits too) and takes its two snapshot points from them, for any format. A
  raw `/v1/completions` prompt has no render: it keeps the scan for the family's
  `reply_header`, which `test_server_toy.py`'s snapshot edges test through raw prompts. For
  Qwen4 the offsets give the points the scan gave: the head is the template's own system turn
  (the effort line and the tools), and the request's system message is a turn after it.
- **Golden helpers** (`tests/model/`): Inkling's sizes and its 48 visit slots move from
  `golden.h` to `inkling_golden.h`; `golden.h` is any model's dump loading. **Not done**: making
  the loader instance-based. `require_golden_from` already takes the variable naming the dump,
  which is what Qwen4's tests use.
- **The CLI test's family list** (`tests/CMakeLists.txt`): matches any list of architectures,
  so a third family does not change it.
- **`bench_engine`** (new): any family's prefill, decode and drafted decode through
  `rf_engine`, with no code of the family's. `bench_forward` and `bench_prefill` stay
  Inkling's: they time what the engine does not expose (a batch of n tokens rewound to a
  position, a seek to a context, a draft block). First numbers (release, 2026-12-11,
  `bench_engine MODEL --draft FILE --reps 3`, a 512-token prompt, 128 decoded, the text one
  paragraph repeated, which flatters the drafters):

  | Model | prefill | decode | drafted | drafts kept a round |
  |---|---|---|---|---|
  | Qwen4 Q4_K_M, MTP | 1809.2 tokens/s | 61.3 | 102.8 | 2.46 |
  | Inkling Q4_K_M, DSpark | 1474.9 | 52.7 | 122.2 | 6.53 |

## 2. Inkling keeps sequences and snapshots; the engine runs the speculation loop

- **Sequences** (`rf_inkling_forward_use`, options `sequences`): each holds its caches, its
  convolution histories and its two-tier copy, carved one after another from one allocation;
  the scratch, arena and stream are shared. `use` swaps the pass's buffer pointers and
  position, so no kernel or launch changed. The family keeps a DSpark drafter a sequence (its
  caches are by position, `max_context + 8` rows; its scratch is small).
- **Snapshots** (`rf_inkling_forward_save`, `_restore`, `_saved`, two of them, Qwen4's terms):
  the global layers' caches and the two-tier copy are by position and need nothing. A snapshot
  copies the histories (3.8 MiB) and, of each window visit's ring, the rows of the 1024
  positions before it (K and V), which the next 2048 tokens would overwrite. `plan_kv` now puts
  the 40 ring slots first, K and V each a ring apart, so that the copy is one strided
  `hipMemcpy2DAsync` a run of rows (at most three runs, where the position wraps the ring or
  the copy's own 1024 rows). 164 MiB a snapshot. The drafter keeps its position and `f_rnn`
  (`rf_inkling_draft_save`, `_restore`). A snapshot ends the rewind of the pass before it, as
  Qwen4's does. A seek drops the snapshots.
- **Clones** (`rf_inkling_forward_clone`, `rf_inkling_draft_copy`): one device copy of the
  sequence's region, and the drafter's caches.
- **The drafter follows every call.** The family's prefill gives the drafter each pass's
  features (`rf_inkling_spec_prompt`, which the speculation loop's prompt already was), and a
  step gives it the one token's. So the drafter is always where the model is, and
  `draft_in_step` goes from the family table, from the engine and from the server's choice of a
  cache. The toy's lagging drafter (`TOY_DRAFT_LAGS`) and the server test of it go with it: no
  family can now lag.
- **The engine runs `rf_spec_run`.** The table's `speculate` becomes `spec`: the family fills a
  `struct rf_spec_model` (its four calls on its state), and the engine runs the loop, with
  `n_draft` cut to the drafter's most. Inkling and Qwen4 hand out the calls their speculation
  files already had (`rf_inkling_spec_model`, `rf_qwen4_spec_model`); the spy family in
  `test_engine_toy` now records what the loop asks its drafter (a round's most, `p_min`, a
  sampled prompt). A family that names no most of its own is cut to its drafter's: the spy's
  test of 100 drafts is now 7.
  `rf_inkling_spec_generate`, `_sample` and Qwen4's two had no user left in `src/`: they are
  helpers of `test_spec.c` and `test_qwen4_spec.c` now, over the same `*_spec_model`.
- So every call in the table is a family's but `use`, `save`, `restore`, `saved` and `clone`,
  which both models now have; the engine still allows a family without them (the spy), and the
  server has the one policy it had, now with Inkling's snapshots in it.

Memory (release, 2026-12-11, `rifosh serve MODEL --draft FILE --context 65536 --slots N`,
`rocm-smi --showmeminfo vram gtt` once `/health` answered): 22337 MiB with 1 slot, 25973 with
2: **3636 MiB a slot** (the global caches 2 GiB, the rings 480 MiB, two snapshots 328 MiB, the
drafter's caches 768 MiB, by their sizes). The server's default is 4 slots at 16384 tokens,
where Inkling held 1 before.

Tests:

- `test_forward_batch`'s new `a_snapshot_keeps_the_window_rings`: a context of 6672, a
  snapshot at 3584 (its window, 2560 to 3584, wraps the ring at 3072), 3072 tokens after it
  (every ring row again), a restore: the next batch's logits have the same bits. A clone of the
  sequence goes back to the same snapshot with the same bits. With the window copy turned off
  by hand the test fails (token 3584's logit 0: 9.90 against 11.50).
- `window_rings_give_the_bits_of_full_caches` ran at a context of 1061, below the 3072 rows
  past which a window visit has a ring at all (since the prefill passes of 2048 made the ring
  that long): it compared full caches with full caches. It now runs past 3072.
- The family suite at a context of 256 has no rings, but now runs Inkling's snapshot, sequence
  and clone cases (5 of 11 were skipped): all pass.

**Not done**: a failed pass does not refuse its sequence until a reset, as Qwen4's do; Inkling's
suite has no way to make a pass fail (`fail_pass`), so the case stays skipped there.

## 3. What phase 4 leaves

- **Runtime `struct rf_hparams`**: not done. Each family has one checkpoint size, and its
  kernels are built for its shapes (Qwen4's `segments_q4_k<8>`, the head sizes of both). The
  loaders already refuse a file whose shapes are not the enums', so a second size is refused,
  not run wrong. Moving the shapes into a run-time struct would touch every host file of both
  families and no test could tell the difference: no file of another size exists here. It is
  the first step of adding a second size of a family, with that file as its test.
- `bench_forward` and `bench_prefill` stay Inkling's (section 1); `bench_engine` is the
  family-free one.

## Checked

- `test_chat` (18, one new: the offsets for both formats), `test_tokenizer` (12, one new),
  `test_engine_toy` and `test_server_toy.*` (the toy family's chats and snapshots) under ASan;
  the golden, CLI and chat tests in release with the models: all passed.
- Section 1, `tools/check.sh` (commit): passes, 426 s, all 69 release tests (both models),
  asan 47, msan 32, tsan 32, fuzz 37. It failed once first: clang-tidy on the prompt
  tokenizer's complexity (the three-stretch loop is a function of its own now).
- Section 2: `test_forward_batch` (14), `test_family_inkling`, `test_engine`, `test_spec`,
  `test_server`, `test_forward_long` on Inkling; the toy's engine, family and server tests under
  ASan; Qwen4's family suites, `test_qwen4_spec` and `test_server` (11). `tools/check.sh`
  (commit): passes, 445 s: release 69, asan 47, msan 32, tsan 32, fuzz 37. It failed once
  first: `release: exports` refused the four speculation wrappers only tests used, which moved
  into the tests.

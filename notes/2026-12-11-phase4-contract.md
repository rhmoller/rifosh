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

## Checked

- `test_chat` (18, one new: the offsets for both formats), `test_tokenizer` (12, one new),
  `test_engine_toy` and `test_server_toy.*` (the toy family's chats and snapshots) under ASan;
  the golden, CLI and chat tests in release with the models: all passed.
- `tools/check.sh` (commit): passes, 426 s, all 69 release tests (both models), asan 47, msan
  32, tsan 32, fuzz 37. It failed once first: clang-tidy on the prompt tokenizer's complexity
  (the three-stretch loop is a function of its own now).

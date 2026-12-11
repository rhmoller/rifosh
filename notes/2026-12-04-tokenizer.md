# 2026-12-04 — A tokenizer: text in, llama.cpp's ids out

Branch `expert-matvec`. `rf_tokenize` (src/rf_tokenizer.c) turns text into the ids llama.cpp's
`llama_tokenize` gives for Inkling 2. `rifosh generate MODEL -p TEXT` (or `-f FILE`) now takes
text. Special tokens are parsed, as llama-tokenize does by default, so a chat turn can be
written out.

## What llama.cpp does, and so what this does

Inkling 2's tokenizer is byte-level BPE (`tokenizer.ggml.model` "gpt2"), pre-tokenizer
"inkling2". llama.cpp maps that to its GPT-4o regex with `ignore_merges` and no BOS
(src/llama-vocab.cpp). Reading the code, step by step:

1. **Special tokens first.** Control tokens (60 here; and user-defined or unknown ones, none
   here) are cut out of the raw bytes, longest first. Without parse_special only
   user-defined ones are.
2. **UTF-8 is decoded leniently.** An invalid sequence costs one byte and becomes U+FFFD.
   Surrogates are accepted. Overlong forms and code points past 0x10FFFF are not.
3. **The regex does not run on the code points.** There is no hand-written splitter for
   this regex in llama.cpp (there are for GPT-2, Llama 3, Qwen 2 and others). It goes to
   `std::regex` on a *collapsed* string. ASCII stays as is; every other code point becomes
   one byte for its class: whitespace (as `\v`), number, letter, punctuation, mark, symbol,
   or other. Consequences that a "real" Unicode regex would not have:
   - A non-ASCII letter counts as both upper and lower case. The regex's `[^a-z]` and
     `[^A-Z]` (each behind a letter-or-mark lookahead) both match it.
   - `\s` is std::regex's: the six ASCII spaces, plus whatever llama.cpp's table calls
     whitespace above 0x7F. ASCII 0x1C-0x1F are not spaces.
   - The class table is llama.cpp's own (src/unicode-data.cpp), so the Unicode version is
     its own. `tools/gen_unicode_classes.py` turns it into `src/rf_unicode_classes.h`
     (2232 runs, binary search).
4. **Matching is ECMAScript backtracking.** Alternatives are tried in order, and the first
   that matches wins, not the longest. rifosh matches the regex by hand
   (`letters`, `match_at`), each alternative in backtracking order, with comments. For
   example, `U* L+` backs off from the longest run of "upper" code points to the first count
   where a "lower" one follows, and `\s+(?!\S)` gives up one space before a non-space.
5. **Words that are tokens stay whole.** Otherwise BPE runs: lowest merge rank first, then
   leftmost, the same queue order as llama.cpp's. A leftover symbol that is not a token falls
   back to its single bytes, and llama.cpp silently drops a byte that has no token of its own
   (rifosh drops it too).

## Checked against llama.cpp

- **Differential, during development:** 105 hand-made and random cases, then 402 more
  (random mixes of scripts, contractions, whitespace runs and special tokens), plus all of
  llama.cpp's docs (230 KB, 76,339 tokens) and llama-vocab.cpp (206 KB). Every id equals
  `llama-tokenize --ids --no-escape`, and `--no-parse-special` agrees as well. The first
  build matched on all of them.
- **`test_tokenizer_llama` (model tier):** 120 of those cases with llama.cpp's ids in
  `tests/data/tokenizer_llama.bin` (158 KB, written by `tools/tokenizer_fixture.py`, which
  runs llama-tokenize): every id the same. Decoding the ids gives back each valid-UTF-8 text.
- **`test_tokenizer` (unit, no model):** a toy vocabulary in an in-memory GGUF
  (`tests/toy_tokenizer.h`). It covers whole words, merge order (rank, then leftmost),
  special tokens (longest first; control or user-defined), invalid UTF-8, the
  capacity/count contract, and the loader's refusals.
- **`fuzz_tokenize`:** arbitrary bytes on the toy vocabulary. The count must not depend on
  the capacity, every id must be in range, and decoding must give back the input with each
  invalid byte as U+FFFD (an independent UTF-8 reader). 1.42M runs in 5 minutes, no
  failure. The seed corpus runs in the gate.

Mutations, one at a time, each caught (U: unit test, M: model test):

| Mutation | Caught by |
|---|---|
| no contractions (`'s`, `'ll`, ...) | M |
| `\s+(?!\S)` keeps the last space | M |
| `U*` without backtracking | M |
| BPE ties go to the rightmost pair | U, M |
| no whole-word lookup (ignore_merges) | U |
| shortest special token first | U |
| invalid bytes as spaces, not U+FFFD | U, M |
| non-ASCII spaces not spaces | M |
| digits four at a time | M |

The two that only the toy vocabulary catches pass on the real one. On the fixture's texts,
BPE happens to rebuild every whole-word token, and no special token contains another.

## Speed

Loading takes ~13 ms (indexing 200,058 tokens and 424,413 merges in open-addressing tables).
Tokenizing runs at ~19 MB/s on real text: 230 KB of docs in 11.9 ms. A 200,000-byte single
word takes 38 ms, a 200,000-space run 62 ms, both the same as llama.cpp's. The BPE scratch
grows with the longest word, not with the text.

## The CLI

`rifosh generate MODEL -p "The capital of France is" -n 12` gives the same 5 tokens as the
golden dump's prompt (371,151451,149879,151194,149884) and the same text as the ids did. A
chat turn from a file:

    <|message_user|><|content_text|>Write a haiku about GPUs.<|end_message|><|message_model|><|content_text|>

gives a haiku (13 prompt tokens). The prompt is limited to 4096 tokens, as before. *Since:* up to
1M tokens
([two-tier](2026-12-04-two-tier-kv.md#a-second-text-the-cli-and-prefill-2026-12-05)).

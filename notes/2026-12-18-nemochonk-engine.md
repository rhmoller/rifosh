# NemoChonk end to end: the engine, its chat format, the server (2026-12-18)

The plan's milestone 5 (notes/2026-12-17-nemochonk-nano-plan.md), before the rest of
milestone 4 (DSA, the rollback ring, flash attention): NemoChonk behind the engine, so that
`rifosh generate` and `rifosh serve` run it, with its chat format, tools and thinking. New:

- `rf_engine_nemochonk.c`: the family (module `engine_nemochonk` in `tools/layers.py`), in
  `rf_families.c`'s list. One sequence, two snapshots, no drafter (the MTP head is a file
  of its own, not loaded yet). Prefill passes of up to 512 tokens.
- `rf_nemochonk_forward.h`: `_prompt` (a prompt of any length, in prefill passes),
  `_position`, `_reset`, and `_save`, `_restore`, `_saved`. A snapshot is GDP's states (every
  block's convolution and delta state, ~30 MiB, laid out in one span so that a reset is one
  memset and a snapshot one copy); the KV caches are by position and need none.
- `rf_chat_nemochonk.c`: the template written out, and the parser of the answers.
- The family suite takes a family without a drafter (`suite_family.draft` null): plain
  decoding to the end of the context; the drafted tests have nothing to check.
  `test_family_nemochonk` passes all 11 (66 s with the load).
- `tests/model/test_server.py` runs NemoChonk too when `RIFOSH_NEMOCHONK` is set: a tool call
  and its result, streaming, the snapshot at the reply, `[INST]` in a message as text.

## The chat template

The published GGUF's `tokenizer.chat_template` is 16 lines: a system prompt, `[INST]`, the
reasoning effort (default low), and no tools or thinking. llama.cpp's PR (#35028) brings
`models/templates/mistralai-NemoChonk.jinja`, 102 lines, with `[AVAILABLE_TOOLS]`,
`[THINK]`, `[TOOL_CALLS]NAME[ARGS]{...}` and `[TOOL_RESULTS]`; llama.cpp's server picks its
Ministral 3 parser for it (`common/parsers/ministral3.cpp`). An agent needs the tools, so
rifosh writes the long one. `tools/fixtures/make_chat_fixtures_nemochonk.py` renders it with
jinja2 into `tests/data/chat_nemochonk.json`: 67 cases, 21 refused; `test_chat` matches all
byte for byte. Deliberate differences: images refused (no vision), OpenAI's effort names
taken as the nearest (none and minimal as low, medium as high, xhigh as max), json_schema
refused as the server refuses `response_format`, and string arguments parsed first, as
llama.cpp's server does. `fuzz/fuzz_chat.c` renders and parses in NemoChonk's format too, with
two seeds of its own: `tools/fuzz.sh chat 300`, 147870 runs in 301 s, no failure.

The model answers `[THINK]REASONING[/THINK]CONTENT[TOOL_CALLS]NAME[ARGS]{...}</s>`, each
bracket a control token. Reasoning and content go out untrimmed: the template writes them
back as they are, so a client that sends the reply back unchanged (reasoning included) has
it reused whole. On the server below: 140 of the 141 cached tokens of a tool-call turn
reused for the next request (the reply's arguments, `{"city": "Oslo"}`, are what the template
writes after parsing them).

### Where the reply starts

The model opens its turn with no header of its own, so the reply's snapshot first went at the
prompt's end. The same chat sent again then started over: the server goes back to a snapshot
only before the prompt's end (it needs a token to run for the logits), and the head (before
the first `[INST]`) was under its 64-token minimum. Now the reply starts before the tag that
closes the prompt (`[/INST]`, or `[/TOOL_RESULTS]`): the same chat again reuses all but that
one token, 155 of 156 on the server below, 19 of 20 in `test_server.py`.

## Measured

`rifosh generate MODEL -p '<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]What is the capital of France? Answer in one sentence.[/INST]' -n 80`,
release, 2026-12-18: the answer `[THINK]...[/THINK]The capital of France is Paris.</s>`;
prompt 27 tokens in 0.116 s; decode 31.26 tok/s (31.99 ms a token). The load took 70.8 s
from disk, the first time after the shards were deleted; 19-48 s from the page cache after.

`rifosh serve MODEL --port 8091` (context 131072), curl, release, 2026-12-18:

| Request | Prompt | Reused | Prefill | Decode |
|---|---|---|---|---|
| system, a tool, "What is the weather in Oslo right now?" | 92 | 0 | 0.27 s | 30.5 tok/s, a call |
| its call and the tool's result sent back | 156 | 140 | 0.09 s | 30.1 |
| a 9033-token prompt (a C file and a question) | 9033 | 0 | 18.97 s (476 tok/s) | 15.7 |

The answer to the long prompt was right. At 9033 tokens decode is half its short-context
speed: attention over 9000 positions costs ~32 ms a token where its K and V are 9 MiB a
block, so it is the attention kernel's work, not the bus (not profiled). Prefill, 950 tok/s
for 512 tokens alone (the prefill entry), is 476 here for the same reason (guess).

The forward pass now makes its stream with `hipStreamCreate`, as Inkling's and Qwen4's do
(it was non-blocking): `tests/model/suite_fail.c` finds the model's stream as the first one
`hipStreamCreate` makes, to fail a pass on purpose. Decode the same: 31.37 and 30.37 tok/s
after, 31.26 before, the command above.

Memory at the server's 131072 tokens, from the layout (not measured): the KV caches 1 GiB (8
blocks x 131072 x 256 x 2 x f16), attention's scores 4 GiB of scratch (512 tokens x 16 heads x
131072 floats), the states and two snapshots ~90 MiB.

## Open

- Attention at long context, decode and prefill (above): first, as an agent's prompts are
  tens of thousands of tokens. The scores' scratch goes with a flash kernel too.
- DSA: past 2048 positions llama.cpp's attention is sparse and this one is dense.
- One sequence: the server's `--slots` gets one conversation cached for NemoChonk.
- `rifosh generate` adds no BOS (`tokenizer.ggml.add_bos_token` is true here): the prompt
  writes `<s>`; the chat template writes it itself.
- The MTP drafter.

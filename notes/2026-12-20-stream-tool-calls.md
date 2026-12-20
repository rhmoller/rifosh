# Incremental tool-call streaming

2026-12-20.

## Problem

While serving NemoChonk on a single-file web game edit (`write_file` / `edit_file` carrying
thousands of tokens of HTML/JS), `rf_chat_stream` buffered the entire tool call in `s->json`
until the closing control token (`</s>` or the next `[TOOL_CALLS]`). At ~45 tok/s, a 5,500+
token tool call sent zero SSE bytes for more than two minutes, leaving clients looking stuck
and tripping their 120 s stream idle timeouts three turns in a row.

## Changes

- **`rf_chat_stream.stream_calls`** (`src/rf_chat.h`, `src/rf_chat.c`, `src/rf_chat_internal.h`):
  opt-in incremental tool-call delta channel (`call_started`, `call_index`, `call_name`,
  `call_args`, `n_streamed`). Non-streamed requests keep `stream_calls = false` and retain
  full validation and compact JSON formatting in `calls[]`.
- **NemoChonk** (`src/rf_chat_nemochonk.c`): once the first non-space byte after `[ARGS]` is
  `{`, opens the streamed call and drains each UTF-8 token straight into `call_args`; non-object
  arguments still fall back to `content`.
- **Qwen4** (`src/rf_chat_qwen4.c`): opens the streamed call on `<function=NAME>`, streams
  parameters typed `"string"` in the tool schema JSON-escaped token-by-token (holding back only
  the 13-byte `"\n</parameter>"` window), and parses non-string parameters on `</parameter>`.
- **Inkling** (`src/rf_chat_inkling.c`): parses the `"name"` / `"args":{` prefix with
  `rf_json_parse`, then streams the inner `args` object while tracking JSON string/brace depth
  so the outer `}` is excluded.
- **Server** (`src/rf_server.c`): sets `ch->out.stream_calls = ch->p->stream`, sends the
  opening delta (`index`, `id`, `type`, `function.name`, initial `arguments`) followed by
  incremental `{index, function: {arguments}}` deltas, and counts `n_streamed` for
  `finish_reason: "tool_calls"`.

## Verification

- `tests/test_chat.c`: added `stream_calls_emit_arguments_incrementally_in_every_format`
  covering NemoChonk, Qwen4 and Inkling.
- `fuzz/fuzz_chat.c`: fuzzed `stream_calls = true` across all three formats, checking UTF-8
  validity and the call cap on every token.
- `tests/test_server_toy.py`: updated `test_tools` to reassemble streamed `delta.tool_calls`
  and assert multi-chunk incremental delivery on long arguments.
- Checked `format-check`, `cppcheck`, `tools/layers.py`, `tools/exports.py`,
  `tools/launchers.py`, all 7 presets (`release`, `asan`, `msan`, `tsan`, `gcc`, `tidy`,
  `fuzz`), and non-model tests across `release`, `asan`, `msan`, `tsan` and `fuzz`.

# Qwen4 tool-parameter schema constraints and `fuzz_constraint` (2026-12-20)

Closes the remaining two gaps in `rf_chat_constraint`:

1. **Qwen4 XML tool-parameter schema enforcement (`src/rf_chat_constraint.[ch]`)**
   - Replaced the unconstrained `WP_TOOL_BODY` pass-through with a byte-level `qxml_state` NFA
     matching `rf_chat_qwen4.c`'s XML tool-call grammar (`<parameter=NAME>...</parameter>`,
     `</function>`, `</tool_call>`), driven directly by each tool's compiled `parameters`
     `SC_OBJECT` node (and honoring `"strict": true` on tool definitions).
   - Enforces declared property names (blocking unknown keys when `additionalProperties: false`
     or `strict: true`), rejects duplicate parameters, blocks `</function>` until all `required`
     parameters have been emitted, enforces unquoted string `enum`/`const` values with optional
     newlines, steps the existing JSON/Schema `jfrontier` for non-string typed parameters
     (`integer`, `number`, `boolean`, `null`, `array`, `object`, unions), and accepts arbitrary
     text (including `<`, stopping cleanly at `</parameter>`) for free `string` / `any`
     parameters.
   - Added `TOK_XML_SAFE` (non-empty, no `'<'`) to `rf_vocab_index` so free-string XML bodies
     and JSON string parameters stay O(1) per token on 248K vocabularies.

2. **libFuzzer target & seed corpus (`fuzz/fuzz_constraint.c`, `fuzz/corpus/constraint/`, `fuzz/CMakeLists.txt`)**
   - Exercises both `rf_constraint_create_json` and `rf_constraint_create_tool` (required and
     named) across Qwen4, Inkling, and NemoChonk formats, verifying compilation never
     crashes/leaks, `rf_constraint_mask` always leaves at least one finite logit, and
     adversarial token stepping stays memory-safe.
   - `tools/fuzz.sh constraint 20` (ASan + UBSan, 2026-12-20): **63,689 runs** in 21 s
     (`3,032 exec/s`, 862 edges, 2,725 features, 0 crashes/leaks/UB).

## Verification

- `test_constraint` (5/5): added `qwen4_tool_parameters_enforce_schema_and_roundtrip` testing
  required params, strict unknown-key rejection, duplicate-key rejection, free strings with
  embedded `<`, unquoted string `enum`, `integer`/`boolean`/`array` schemas, zero-param strict
  tools, and round-trip parsing through `rf_chat_stream_token`.
- `fuzz_corpus.constraint` replays the 5 seed files across `release`, `asan`, `msan`, `tsan`,
  `gcc`, and `fuzz` presets.

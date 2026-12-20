# Coding-agent serving improvements: prefix caching, suffix-lookup & sampled drafting, constrained decoding (2026-12-20)

Implements three coding-agent-focused serving improvements on branch `coding-agent`:

1. **Prefix-cache fixes and diagnostics** (`src/rf_chat_inkling.c`, `src/rf_server.c`):
   - **Inkling reply-boundary snapshot:** `rf_chat_inkling.c` now places `p->reply_start`
     right before the prompt's closing `<|end_message|>` (or `<|content_model_end_sampling|>`),
     matching NemoChonk's placement before `[/INST]`. `struct generation` in `src/rf_server.c`
     carries an explicit `bool chat` flag so Inkling chats without `tools` (`head_end == 0`) are
     no longer misclassified as raw `/v1/completions` prompts, and `save_points` skips redundant
     `RF_SNAPSHOT_REPLY` copies when already saved at that position. Resending an Inkling chat
     or sending back an edited reply now restores `RF_SNAPSHOT_REPLY` at `n_prompt - 1` instead
     of falling back to the head snapshot.
   - **Cache-miss divergence logging:** whenever a prompt does not extend a cached slot cleanly
     (either restoring a snapshot or starting over), `reuse_or_reset` logs the exact divergence
     offset and log-safe escaped snippets of the cached vs prompt tokens (`cache N: diverged at
     token P/L (cached id("..."), prompt id("..."))` or `prompt ended at cached token P/L`).
   - (Prefill cancel-on-disconnect and `usage.prompt_tokens_details.cached_tokens` were already
     present.)

2. **Suffix-tree prompt-lookup drafter and sampled adaptive draft policy** (`src/rf_lookup.[ch]`,
   `src/rf_spec.[ch]`, `src/rf_engine.[ch]`, `src/rf_{inkling,qwen4,nemochonk}_spec.[ch]`,
   `src/rf_engine_{inkling,qwen4,nemochonk}.c`, `src/rf_server.c`):
   - **`rf_lookup`:** a pure-C 3-gram hash-chain suffix lookup over a 65,536-token sliding
     window (~768 KiB host memory, zero VRAM, skips negative image placeholder tokens) that
     finds the longest, most-recent matching suffix up to 16 tokens and proposes up to 2/4/7
     continuation tokens for 3/4/5+ token matches.
   - **Hybrid and standalone (`--draft lookup`) modes:** when a neural drafter (DSpark, MTP,
     DFlash2) is loaded, `rf_spec_run` queries `rf_lookup` first (requiring a 5+ token match,
     with a brief 2-round cooldown on a 0-accepted match), bypassing the GPU drafter pass on
     verbatim code copies/edits. Passing `--draft lookup` enables zero-VRAM lookup-only
     speculative decoding on any of the three model families. `rf_server.c` seeds `rf_lookup`
     with the full cached conversation (`s->m->seq[0..n_prompt)`) via
     `rf_engine_set_lookup_history`, so cached file reads and tool outputs stay indexed across
     turns.
   - **Sampled adaptive draft policy:** under sampling (`sampler != nullptr`), `rf_spec_run`
     tracks a rolling EWMA of accepted drafts per neural round (`0.75 * ema + 0.25 * accepted`),
     caps each round's draft request to `ceil(ema) + 1` (1 when `ema < 0.4`), and backs off
     1/2/4 rounds on consecutive zero-acceptance streaks while keeping seeded sampled tokens
     bit-for-bit identical to plain decoding.

3. **`tool_choice` and JSON-Schema constrained decoding** (`src/rf_chat_constraint.[ch]`,
   `src/rf_server.c`):
   - **`rf_vocab_index`:** pre-decodes each loaded model's vocabulary once at `load_model` into
     a contiguous byte arena with per-token flags (`TOK_SPECIAL`, `TOK_STR_SAFE`, `TOK_WS`).
   - **`rf_constraint`:** compiles OpenAI `response_format` (`json_object` and `json_schema`
     with `type` [single or array], `properties`, `required`, `additionalProperties`, `strict`,
     `items`, `minItems`/`maxItems`, `enum`, `const`, `anyOf`/`oneOf`, and local
     `$defs`/`definitions` `$ref`) and `tool_choice` (`"required"` and
     `{"type":"function","function":{"name":...}}`) into a compact byte-level NFA frontier with
     a consecutive-whitespace cap and chat-format wrappers for Qwen4, Inkling, and NemoChonk
     (allowing thinking blocks before the constrained JSON/tool output, and enforcing tool
     `parameters` schemas for Inkling and NemoChonk).
   - **Fast host-side logit masking:** rejects >95% of tokens per step via a 256-bit first-byte
     mask or single `TOK_STR_SAFE` flag before stepping remaining candidates; integrates directly
     into `decode()` and `pick()`, working with both plain and speculative decoding.

## Verification & measurements (release, 2026-12-20)

- **Unit & toy server tests:**
  - `test_chat` (25/25): updated Inkling `reply_start` assertion right before `<|end_message|>`.
  - `test_spec_run` (8/8): added tests for `rf_lookup` (longest/most-recent match, image-token
    skipping), lookup-only mode (`m->draft == nullptr`), hybrid lookup + neural mode, and
    sampled adaptive draft capping/backoff.
  - `test_constraint` (4/4): strict RFC 8259 + multi-byte BPE tokens, full JSON Schema
    (`properties`, `required`, `additionalProperties: false`, `integer`, `enum`, `anyOf`,
    `$defs`/`$ref`), 20/20 adversarial random-logit schema generation trials, and forced
    `tool_choice` across Qwen4, Inkling, and NemoChonk.
  - `test_server_toy` (5/5 suites): verifies cache divergence logging, `json_object`,
    `json_schema` (including overriding non-JSON logits), forced `tool_choice` (`"required"` and
    named), and 400 validation errors.
  - `tests/model/test_server.py`: added Inkling reply-snapshot resend and edited-reply checks.
- **Measured on Inkling 2 Mini Q4_K_M + DSpark Q8_0 (release, 2026-12-20):**
  - **Code-edit rewrite** (`rifosh generate` adding a declaration to `src/rf_lookup.h`, 260 tok):
    - Plain: `50.70 tok/s` (`19.72 ms/tok`)
    - `--draft lookup` (zero VRAM): **`131.48 tok/s`** (`7.61 ms/tok`, **2.59×**, 226/226
      accepted = 100%, 7.85 tok/pass)
    - Hybrid `--draft dspark`: **`131.22 tok/s`** (`7.62 ms/tok`, **2.59×**)
  - **Sampled code generation** (`rifosh serve`, `temperature = 1.0`, `seed = 7`, 120 tok):
    - Plain: `52.5 tok/s` (2.28 s)
    - DSpark + sampled adaptive policy: **`93.8 tok/s`** (1.28 s, **1.79×**)
  - **Live server constrained decoding + prefix cache** (`rifosh serve` Inkling + DSpark):
    - Strict `json_schema` (`required`, `integer`, `enum`, `additionalProperties: false`):
      `{"language": "Rust", "paradigm": "systems", "year": 2015}` at `52.0 tok/s` (drafted).
    - Forced named `tool_choice` (`get_weather`) on a prompt explicitly asking not to call
      tools: emitted `get_weather({"city":"Tokyo"})`, `finish_reason: "tool_calls"`.
    - Resent Inkling chat: `cache 1: back to its snapshot at token 18 of 34`, `18/19` prompt
      tokens reused in 0.02 s; cache misses log exact divergence token and decoded snippets.

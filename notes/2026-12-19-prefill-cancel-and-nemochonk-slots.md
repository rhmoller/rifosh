# Responsive long prefills and multiple NemoChonk sequences (2026-12-19)

Testing botface against `rifosh serve nemochonk` exposed two server gaps under an agent workload
with subagents and long prompts:

1. **A disconnected client's prefill ran to completion.** `between_tokens()` (which checks
   `client_left`, `g_stopping`, and answers light `GET`/`OPTIONS` requests) ran only between
   decoded tokens, never during prefill. When botface aborted a subagent 27 s into an ~85K-token
   prefill, the server kept prefilling for 105 more seconds before noticing the closed socket,
   blocking the next request's headers for 105 s. Long streaming prefills also sent no SSE
   keepalive comments, risking client idle timeouts past 120 s.
2. **NemoChonk kept only one sequence regardless of `--slots`.** Every alternation between a
   parent session and a subagent (or two subagents) evicted the cache and forced a full
   re-prefill (`cacheRead: 0`).

## Changes

- **Chunked prefill in `src/rf_server.c`:** `prefill_to()` now feeds prompts in steps of
  `PREFILL_STEP` (2048 tokens — a full prefill pass for Inkling/Qwen4 and four 512-token passes
  for NemoChonk). Between chunks it calls `between_tokens()`, stops cleanly if the client left
  or `g_stopping` is set (keeping whatever prefix was already prefilled in `s->cache`), and
  emits `: prefill <done>/<total>\n\n` SSE comments on streaming requests when fresh prompt
  tokens exceed `PREFILL_STEP`. `generate()` also chunks any remaining prompt past
  `PREFILL_STEP` before `decode()`/`speculate()`, leaving 1..`PREFILL_STEP` tokens for the
  final pass.
- **Multiple sequences in `src/rf_nemochonk_forward.c` / `.h` and `src/rf_engine_nemochonk.c`:**
  Per-sequence device buffers (KV caches, GDP state ring, snapshots, drafter KV cache, `h_rows`,
  and `context_rows`) live in one `q->device` allocation per sequence (`seq_bytes`), separate
  from the shared pass scratch (`scratch_device`). Added `rf_nemochonk_forward_use()`,
  `rf_nemochonk_forward_sequences()`, and `rf_nemochonk_forward_clone()`, wired into
  `rf_engine_nemochonk` with `.sequences = e->o.sequences`.

## Verification

- Added `test_during_a_long_prefill` to `tests/test_server_toy.py`: verifies increasing
  `: prefill done/total` comments, `GET /health` during prefill (< 1 s), prompt cancellation on
  client disconnect mid-prefill (< 1.5 s, logged as `the client left`), and prompt shutdown on
  SIGTERM mid-prefill (< 1.5 s).
- `tests/family_suite.c` covers multi-sequence isolation (`sequences_do_not_see_each_other`),
  cloning (`a_clone_is_a_copy`), and per-sequence failure isolation
  (`a_failed_pass_costs_its_sequence_until_a_reset`) automatically once `e->sequences >= 2`.

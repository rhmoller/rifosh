# The server's backlog items, looked into (2026-12-11)

The Server section of [backlog.md](backlog.md), item by item: what the code does, what it
costs, and what a fix would be. Nothing in `src/` changed.

How it was measured (release, 2026-12-11, `main` at 2410c17):

- The toy server (`build/release/tests/rifosh_toy serve toy.gguf --context 4096`, no GPU)
  with `TOY_PASS_MS=20`, so that a token takes 20 ms, and a Python script of raw sockets
  (kept in the session's scratchpad, not in the tree): the server's log says when a reply
  ended and how many tokens it had.
- `rifosh tokenize MODEL FILE`, timed by the shell, on one word of `a` and on README.md
  repeated, each 0.5, 2 and 8 MiB.
- Each vocabulary's longest token, in raw bytes (GPT-2's byte mapping undone), read from the
  GGUF header.

## 1. A client that leaves is noticed only at the next write

Only a stream writes as it goes. Measured on the toy:

| Reply | Client gone at | Server stopped at | Tokens made |
|---|---|---|---|
| streamed, 300 tokens asked | 0.5 s | 0.51 s | 25 |
| not streamed, 300 tokens asked | 0.5 s | 6.05 s | 300 |

So a non-streamed request whose client gives up (a timeout, a closed tab) runs to its end. A
request with no `max_tokens` runs to the context: 16384 tokens at Qwen4's 61 tok/s is ~4.5
minutes of the GPU for nobody (arithmetic from `bench_engine`'s rate, not run), and every other
request waits behind it (section 2).

A fix: every token, or every 50 ms, `poll` the client's socket with no wait for `POLLRDHUP`
(its end closed) and stop as `emit` stops for `the client left`. A client that half-closes
after its request would look gone; cpp-httplib, under llama.cpp's server, takes a peeked read
of 0 bytes as closed too. A prefill pass cannot be stopped inside, but a prompt of several
passes could be between them. Small; the toy can test it as the script above does.

## 2. One request at a time, and `/health` waits too

Not only generation is one at a time: the server reads nothing from any other connection
while a reply generates. On the toy, `GET /health` sent 0.3 s into a 150-token reply was
answered 2.72 s later, when the reply ended. On a real model a health check, `/v1/models` or a
CORS preflight waits up to minutes and a client's timeout calls the server dead.

A fix, short of batching: the same check between tokens (section 1) also polls the listener
and the other connections, and answers what needs no model (`GET`, `OPTIONS`); a `POST` stays
in its buffer until the reply ends. The connections would move into `struct server`.
Medium: `answer_buffered` called from inside a generation must not start another.

Batching requests together is the architecture review's open question (2.1); not looked at
again.

## 3. A prompt that cannot fit is still tokenized

The longest token: Inkling 46 bytes, Qwen4 128. A prompt of more bytes than context x longest
cannot fit, whatever it says: at the default context of 16384 that is 736 KiB for Inkling and
2 MiB for Qwen4, against a body limit of 32 MiB.

`rifosh tokenize`, seconds (the model file's header alone: 0.03):

| Input | Inkling | Qwen4 |
|---|---|---|
| one word, 0.5 MiB | 0.14 | 0.18 |
| one word, 2 MiB | 0.56 | 0.77 |
| one word, 8 MiB | 2.72 | 3.72 |
| text, 0.5 MiB | 0.06 | 0.05 |
| text, 2 MiB | 0.13 | 0.10 |
| text, 8 MiB | 0.42 | 0.29 |

Linear: a word costs ~0.33 s a MiB (Inkling) and ~0.45 (Qwen4), text 5-13 times less. So a
32 MiB word holds the server 11-15 s (the note of 2026-12-05 measured 18 s), and every
connection waits (section 2). Refused by size first, the worst a prompt can cost at the default
context is ~0.2 s (Inkling) and ~0.8 s (Qwen4); at 65536, ~1 s and ~3.7 s.

A fix: the tokenizer knows its longest token once loaded; the server refuses a text prompt (a
chat's rendered text, a completion's string) of more bytes than context x longest with the
400 it gives for a prompt that does not fit, before any BPE. Small, testable on the toy.

## 4. The prompt rate counts only the new tokens

`timings.prompt_per_second` (and hipfire's `prefill_tok_s`) divide the tokens not taken from
the cache by the prefill's time. llama.cpp's server does the same (`prompt_n` is
`n_prompt_processed`, `tools/server/server-common.cpp`, llama.cpp at 351214714), and also
sends `cache_n`, the cached tokens, which rifosh's `timings` lacks (it is in
`usage.prompt_tokens_details.cached_tokens`). So the low rate on a turn that is nearly all
cache is llama.cpp's meaning, not a bug: a client that shows it should show it beside
`cache_n`. A fix: add `cache_n`. Trivial.

## 5. Parameters ignored or refused

- `n` other than 1: refused (400), as the note says.
- `logprobs`: **ignored**, not refused as the server note of 2026-12-05 has it. Nothing reads
  it; a completion answers `"logprobs":null`. A client that asks gets no error and no
  logprobs.
- `tool_choice` and `response_format`: ignored. `"none"` still renders the tools, so the model
  may call one; `"required"` or a named function is not enforced; `json_object` and
  `json_schema` get whatever text the model writes.

What a fix could be: refuse what is not done, with a 400 that names it, rather than answer
something else: `logprobs: true`, `tool_choice` other than `"auto"` and `"none"`,
`response_format` other than `"text"`. `"none"` can be honoured by rendering no tools. Real
`logprobs` need the logits on the host for each kept token (the sampled path has them, the
greedy and drafted ones pick on the device) and a log-softmax over the vocabulary (guess:
~0.5 ms a token on the CPU). JSON output needs constrained sampling (a grammar): large.

## 6. A client that stops reading

Nothing new since the audit's finding 4 (2026-12-06): the kernel queues ~2.7 MB of a reply
(13000 tokens of a chat stream) before `send_all` waits, and then for at most 120 s. While it
waits nothing else is served (section 2).

## 7. Inkling's failed pass, as the server sees it

A failed generation empties its cache slot (`generate`: `s->cache->n = 0`). The next request
for that slot resets its sequence, and a slot of 0 tokens lends no head (`head_of` wants
`head <= c->n`). So the server never goes on from a failed Inkling sequence; what is missing
is the engine's own refusal, which only a caller other than the server would meet. It belongs
with the architecture items, not the server's.

## What to build, in order of worth for the cost

1. Refuse a prompt by its bytes (section 3): small, a worst case of 18 s down to under 1 s.
2. Notice a client that leaves, between tokens (section 1): small, minutes of GPU.
3. Refuse the parameters not done (section 5): small, no silent wrong answers.
4. `cache_n` in `timings` (section 4): trivial.
5. Answer `GET` and `OPTIONS` during a reply (section 2): medium.

Not proposed: `logprobs` and JSON output (wanted by a client first), batching (the review's
question), a reply queue (the audit's numbers).

## Built (2026-12-11, the same day)

All five, in `rf_server.c` and `rf_tokenizer.c`:

1. **A prompt refused by its bytes.** The tokenizer keeps its longest token's bytes
   (`rf_tokenizer.longest`, from the vocabulary at load). A prompt of more bytes than the
   context holds tokens of that length is refused before any BPE: "the prompt is at least N
   tokens". `test_tokenizer`'s new property checks that no text of n bytes is fewer than
   n / longest tokens, with control tokens and invalid UTF-8 in it. The toy server refuses 20
   MiB of one word in under 3 s (`test_limits`; it took seconds to tokenize before).
2. **Between tokens** (`between_tokens`, from `emit`, every 50 ms at most): whether the
   client's socket reads as closed (`poll`, then a peeked `recv` of nothing), and if so the
   reply stops as when a stream's write fails.
3. **Refused, not ignored:** `logprobs` (true or a number), `top_logprobs`, `tool_choice`
   other than `"auto"` and `"none"`, `response_format` other than `{"type": "text"}`.
   `"none"` takes every `tools` key out of the parsed request before the render.
4. **`cache_n`** in `timings`.
5. **The others answered during a reply**, from the same check: the listener and the other
   connections, polled without waiting; what they sent is answered up to their first POST,
   which is held (`conn.held`) and answered when the reply ends (the next round then polls
   without waiting). A new connection never takes the busy one's slot.

Measured again with the script of the top (release, toy, 20 ms a pass):

| | Before | After |
|---|---|---|
| A not-streamed reply whose client left at 0.5 s | 300 tokens, 6.05 s | 27 tokens, 0.55 s |
| `/health` 0.3 s into a reply | answered after 2.74 s | after 0.06 s |
| A stream whose client left at 0.5 s | 0.51 s | 0.51 s |

Tests (`test_server_toy.py`): `test_between_tokens` (a GET and an OPTIONS answered during a
reply in under a second, the POST pipelined behind them answered after it, a client that
leaves a not-streamed reply ends it with fewer than 100 of 300 tokens), `test_tool_choice`,
the refusals in `test_parameters`, `cache_n` in `test_reuse_is_exact`.

On the way: gcc's analyzer took the cache slots' token arrays, freed one by one, for a leak
once `struct server` grew. They are one allocation now. Tidy took `emit` → `between_tokens` →
`answer_buffered` → `route` → `emit` for recursion; the light path has its own loop
(`answer_light`, `route_light`) that cannot reach a POST, so there is no such chain.

What is left: a POST that arrives during a reply still waits for it (one model, one request);
a buffer that fails in a request answered during a reply also counts against the reply's
(`rf_buf_failures` is one count), which then ends as out of memory; a prefill of several passes
does not look between them.

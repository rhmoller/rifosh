# 2026-12-12: the server refuses web pages, waits for no client during a reply, and says 100 Continue

Asked: look for bugs and security issues. A read of the code that takes outside bytes (the
server, rf_http, rf_json, rf_chat, the tokenizer's marked spans, rf_gguf, the loader's
checks, rf_config) found no memory error; the parsers are bounded and fuzzed. It found three
problems in how the server treats clients, fixed here, and two small ones, left (Open).

## 1. Any web page could call the server

Every answer carried `Access-Control-Allow-Origin: *`, and no request was refused for its
`Origin`, `Host` or `Content-Type`. A page on any site the user has open could POST to
`http://127.0.0.1:8080/v1/chat/completions` (as `text/plain`, a request the browser sends
without a preflight) and read the answer. With it the page could:

- run the models, as long as it liked;
- push the agent's cached conversations out (a new conversation takes the slot used longest
  ago: two requests empty both default slots, and the agent's next turn prefills up to 131072
  tokens again, ~90 s at ~1420 tok/s (guess from the README's prompt speed));
- load a model the request names, which unloads the other one used longest ago when memory
  is short;
- tell whether a prompt it guesses starts like a cached conversation (`cached_tokens`). Only
  at the cache's end or its snapshots, not token by token: a weak leak.

Now a request that names an `Origin` is refused with a 403, unless `--cors ORIGIN` names that
origin (`*`: any). Browsers name the page's origin in every request a script makes to
another site, and in every POST; clients that are not browsers name none, so they are
answered as before (the toy test checks a POST without an Origin). Answers carry CORS headers
only with `--cors`. `cors = ...` in the models file is a setting of the server, like `host`
and `port`: two models may not ask for different ones.

A DNS rebinding page (its name turned to 127.0.0.1) is refused too: its POST names its own
origin. Its GETs do not, and it could read `/v1/models` and `/health` (the models' names).
Not closed: a `Host` check would refuse a server reached by a name the user gave it
(guess: rare), and the names are little to read.

Not done: a key (`Authorization: Bearer`). With `--host` other than loopback anyone on the
network can still call; the README says the default is 127.0.0.1.

## 2. A client that took nothing stopped another's reply

Between the tokens of a reply the server answers the other connections' GETs
(`serve_others`). It sent them with `send_all`, which waits while the client's buffer is
full, up to the connection's patience (120 s). A client that pipelined thousands of
`GET /health` and read nothing stopped the reply for that long; the next one, again.

Now an answer between tokens waits for no one: a connection whose socket has no room
(`poll` for `POLLOUT`) is held, as a POST is, and answered after the reply, where waiting is
allowed (`test_a_slow_reader_gets_everything`: a slow reader still gets every answer). An
answer that finds room but does not fit is cut, and its connection dropped (patience 0).

## 3. `Expect: 100-continue` was never answered

curl sends `Expect: 100-continue` with a body past 1 MiB and waits for a `100 Continue`
before sending it, 1 s at most (measured below). A long chat is past 1 MiB. Now the server
sends the 100 once, when the head asks for it and the body has not all come (HTTP/1.1 only,
as RFC 9110 says).

## Measured

The new toy tests, before (main's `rf_server.c`, built against the new head writer) and
after, on the asan preset, 2026-12-12, by calling the test functions of
`tests/test_server_toy.py` one by one:

| Test | main | this branch |
|---|---|---|
| a 300-token reply (10 ms a pass) while a client reads nothing, patience 30 s | 33.2 s | 3.2 s |
| a `GET /health` sent 1 s into it | 29.55 s | 0.10 s |
| `Expect: 100-continue` without its body: what comes in 2 s | nothing | `100 Continue` |

And curl 8.23 POSTing a completion (`--data-binary @file`, 3 runs each) to the toy server of
the asan preset, 2026-12-12: a 0.9 MiB body took 0.006 s on main; a 1.2 MiB body, which curl
sends with `Expect: 100-continue` (`curl -v` shows it), 1.01-1.03 s on main and 0.054-0.057
s on this branch (the gate was building alongside for these).

Tests: `test_web_pages` (requests group), `test_a_deaf_client_during_a_reply` and
`test_expect_continue` (connections), the cors setting of two models in
`test_several_models`, `expect_100_continue` and the CORS head in `tests/test_http.c`. The
serve fuzz target takes a `100 Continue` before an answer and has a bit of its first byte for
`--cors` (`HOW_CORS`), with seeds `origins`, `origins-no-cors` and `expect-continue`; the HTTP
target a seed `expect`.

## Open

- The log takes a request's `model` as it came (up to 64 bytes, in the 404's message): escape
  sequences and newlines reach the terminal. Small.
- `chat_token` and `completion_token` decode a token into 512 bytes and drop the rest. The
  longest token is 46 bytes for Inkling, 128 for Qwen4 (notes/2026-12-11-server-backlog.md),
  so nothing is lost now; `tokenizer.longest` would size it.

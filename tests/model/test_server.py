#!/usr/bin/env python3
"""
`rifosh serve` end to end, over HTTP, with only the standard library: the endpoints, a tool call
and its result sent back, streaming as OpenAI clients parse it, stop strings, the cache reused
for a continued prompt (greedy: the same tokens as a cold start), errors, and a clean SIGTERM.

With the drafter an answer sampled with a seed is the one of a server without it. Then Qwen4
with its MTP drafter: greedy text drafted, stopped and continued from the cache is the text of
a server without the drafter, and so is an answer sampled with a seed.

Usage: test_server.py RIFOSH_BINARY. Needs a GPU, and RIFOSH_MODEL and RIFOSH_DRAFT (Inkling 2
Mini and its drafter), or RIFOSH_QWEN4 and RIFOSH_QWEN4_MTP, or both; exits 77 (skipped) with
neither. Labels: model, gpu.
"""

import json
import os
import re
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

FAILURES = []


def check(ok, what):
    print(("ok   " if ok else "FAIL ") + what, flush=True)
    if not ok:
        FAILURES.append(what)


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Server:
    def __init__(self, binary, port, model, draft, slots=None, env=None):
        self.base = f"http://127.0.0.1:{port}"
        drafting = ["--draft", draft] if draft else []
        slotted = ["--slots", str(slots)] if slots else []
        self.proc = subprocess.Popen(
            [binary, "serve", model, *drafting, *slotted, "--port", str(port), "--context",
             "4096"],
            stderr=subprocess.PIPE, text=True, env=dict(os.environ, **(env or {})))
        deadline = time.time() + 120
        while time.time() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError("the server exited: " + self.proc.stderr.read())
            try:
                if self.get("/health")["status"] == "ok":
                    return
            except OSError:
                time.sleep(0.2)
        raise RuntimeError("the server did not come up")

    def request(self, method, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data, {"content-type": "application/json"},
                                     method=method)
        try:
            with urllib.request.urlopen(req, timeout=300) as r:
                return r.status, r.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def get(self, path):
        return json.loads(self.request("GET", path)[1])

    def post(self, path, body):
        status, text = self.request("POST", path, body)
        return status, json.loads(text)

    def stream(self, path, body):
        """The data of each server-sent event, as a client reads them."""
        status, text = self.request("POST", path, dict(body, stream=True))
        events = [e[len("data: "):] for e in text.split("\n\n") if e.startswith("data: ")]
        return status, events

    def stop(self, timeout=120):  # a sanitizer's exit report takes a while
        self.proc.send_signal(signal.SIGTERM)
        try:
            code = self.proc.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            code = None
        return code, self.proc.stderr.read()


TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Current weather in a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                   "required": ["city"]}}}]


def test_endpoints(s):
    models = s.get("/v1/models")
    check(models["object"] == "list" and len(models["data"]) == 1, "/v1/models lists the model")
    status, _ = s.request("OPTIONS", "/v1/chat/completions")
    check(status == 204, "OPTIONS answers 204 (CORS preflight)")
    status, body = s.post("/v1/nope", {})
    check(status == 404 and "error" in body, "an unknown path is 404 with an error object")


def test_connections(s):
    """An idle keep-alive connection must not hold up another (HTTP clients pool them)."""
    port = int(s.base.rsplit(":", 1)[1])
    idle = socket.create_connection(("127.0.0.1", port))
    idle.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n")
    first = idle.recv(4096)
    start = time.time()
    status, _ = s.request("GET", "/v1/models")
    check(first.startswith(b"HTTP/1.1 200") and status == 200 and time.time() - start < 2,
          f"a second connection is answered while the first idles ({time.time() - start:.2f} s)")
    # two requests in one write, on the idle connection: both answered, in order
    idle.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\nGET /nope HTTP/1.1\r\nHost: x\r\n"
                 b"Connection: close\r\n\r\n")
    got = b""
    while True:
        piece = idle.recv(4096)
        if not piece:
            break
        got += piece
    idle.close()
    check(got.count(b"HTTP/1.1 ") == 2 and got.index(b"200 OK") < got.index(b"404"),
          "pipelined requests are answered in order, then the connection closes")


def test_chat_and_tools(s):
    msgs = [{"role": "user", "content": "What is the weather in Oslo? Use the tool."}]
    status, r = s.post("/v1/chat/completions",
                       {"messages": msgs, "tools": TOOLS, "temperature": 0, "max_tokens": 512})
    choice = r["choices"][0]
    calls = choice["message"].get("tool_calls") or []
    check(status == 200 and choice["finish_reason"] == "tool_calls" and len(calls) == 1 and
          calls[0]["function"]["name"] == "get_weather" and
          json.loads(calls[0]["function"]["arguments"]).get("city") == "Oslo",
          "a tool call, with its arguments as a JSON string")
    check(bool(choice["message"].get("reasoning_content")), "the reasoning comes apart")
    if not calls:
        return
    msgs.append(choice["message"])
    msgs.append({"role": "tool", "tool_call_id": calls[0]["id"],
                 "content": json.dumps({"temp_c": 4, "sky": "rain"})})
    status, r = s.post("/v1/chat/completions",
                       {"messages": msgs, "tools": TOOLS, "temperature": 0, "max_tokens": 512})
    content = r["choices"][0]["message"]["content"] or ""
    check(status == 200 and r["choices"][0]["finish_reason"] == "stop" and "4" in content,
          "the answer after the tool result uses it: " + repr(content))
    check(r["usage"]["prompt_tokens_details"]["cached_tokens"] > 0,
          "the follow-up reuses the cached conversation")


def test_stream(s):
    body = {"messages": [{"role": "user", "content": "Say hello in French."}],
            "temperature": 0, "stream_options": {"include_usage": True}}
    status, events = s.stream("/v1/chat/completions", body)
    check(status == 200 and events and events[-1] == "[DONE]", "a stream ends with [DONE]")
    chunks = [json.loads(e) for e in events[:-1]]
    content = "".join(c["choices"][0]["delta"].get("content") or ""
                      for c in chunks if c["choices"])
    reasons = [c["choices"][0]["finish_reason"] for c in chunks if c["choices"]]
    usage = [c["usage"] for c in chunks if c.get("usage")]
    check(chunks[0]["choices"][0]["delta"].get("role") == "assistant", "the first chunk has the role")
    check(reasons[-1] == "stop" and all(r is None for r in reasons[:-1]),
          "only the last choice chunk has a finish_reason")
    check("bonjour" in content.lower(), "the streamed content: " + repr(content))
    check(len(usage) == 1 and chunks[-1]["choices"] == [] and usage[0]["completion_tokens"] > 0,
          "include_usage: one last chunk with no choices and the usage")
    last = [c for c in chunks if c["choices"]][-1]
    check(last.get("timings", {}).get("decode_tok_s", 0) > 0,
          "the last choice chunk carries the timings, asked for or not")
    status, r = s.post("/v1/chat/completions", dict(body, stream=False))
    check(r["choices"][0]["message"]["content"] == content,
          "streamed and not streamed give the same content")
    t = r["timings"]
    check(t["prefill_tok_s"] > 0 and t["decode_tok_s"] > 0 and
          t["prompt_n"] == r["usage"]["prompt_tokens"] -
          r["usage"]["prompt_tokens_details"]["cached_tokens"],
          f"timings: prefill {t['prefill_tok_s']:.0f} tok/s over {t['prompt_n']} new tokens, "
          f"decode {t['decode_tok_s']:.0f} tok/s")


def test_completions(s):
    status, r = s.post("/v1/completions", {"prompt": "def fib(n):\n", "max_tokens": 80,
                                            "temperature": 0, "stop": ["\n\n", "return 1"]})
    text = r["choices"][0]["text"]
    check(status == 200 and r["choices"][0]["finish_reason"] == "stop" and "return 1" not in text
          and "return" in text, "a stop string ends the text before it: " + repr(text))
    status, r = s.post("/v1/completions", {"prompt": "Once upon a time", "max_tokens": 5,
                                            "temperature": 0})
    check(r["choices"][0]["finish_reason"] == "length" and r["usage"]["completion_tokens"] == 5,
          "max_tokens ends with finish_reason length")
    ids = r["usage"]["prompt_tokens"]
    status, r2 = s.post("/v1/completions", {"prompt": [1, 2, 3], "max_tokens": 1, "temperature": 0})
    check(status == 200 and r2["usage"]["prompt_tokens"] == 3 and ids > 0,
          "a prompt of token ids")


def test_reuse_is_exact(s):
    """
    A short run, then the same text continued from the cache, against one long run from cold.
    (Not a continued prompt against the same prompt cold: a cold start runs the whole prompt
    through prefill's f16 products, which round differently from the decode passes that made the
    cache, so a near-tie can go the other way. Here the cache's tokens came from decode passes in
    both runs, and the continuation feeds one token, which prefill runs as a batch: the same bits.)
    """
    base = "<|message_user|><|content_text|>Explain how a hash table works.<|end_message|>"
    greedy = {"temperature": 0}
    short = s.post("/v1/completions", dict(greedy, prompt=base, max_tokens=30))[1]
    text = short["choices"][0]["text"]
    warm = s.post("/v1/completions", dict(greedy, prompt=base + text, max_tokens=50))[1]
    usage = warm["usage"]
    check(usage["prompt_tokens_details"]["cached_tokens"] >= usage["prompt_tokens"] - 1,
          f"the continued text reuses the cache ({usage['prompt_tokens_details']['cached_tokens']}"
          f" of {usage['prompt_tokens']} tokens)")
    s.post("/v1/completions", dict(greedy, prompt="unrelated", max_tokens=1))
    cold = s.post("/v1/completions", dict(greedy, prompt=base, max_tokens=80))[1]
    check(cold["usage"]["prompt_tokens_details"]["cached_tokens"] == 0,
          "another prompt starts over")
    check(text + warm["choices"][0]["text"] == cold["choices"][0]["text"],
          "greedy, 30 tokens and 50 more from the cache are the 80 of one run")
    sampled = {"temperature": 0.8, "top_k": 40, "seed": 11, "max_tokens": 60}
    a = s.post("/v1/completions", dict(sampled, prompt="Tell me a story."))[1]
    s.post("/v1/completions", dict(greedy, prompt="unrelated", max_tokens=1))
    b = s.post("/v1/completions", dict(sampled, prompt="Tell me a story."))[1]
    check(a["choices"][0]["text"] == b["choices"][0]["text"], "the same seed, the same sample")


def test_errors(s):
    for body, what in [({"messages": [{"role": "user", "content": "x"}], "temperature": -1},
                        "a temperature out of range"),
                       ({"messages": [{"role": "user", "content": "x"}], "n": 2}, "n = 2"),
                       ({"messages": [{"role": "user", "content": [
                           {"type": "image_url", "image_url": {"url": "x"}}]}]}, "an image"),
                       ({"prompt": "x" * 40000}, "a prompt longer than the context")]:
        path = "/v1/completions" if "prompt" in body else "/v1/chat/completions"
        status, r = s.post(path, body)
        check(status == 400 and isinstance(r.get("error", {}).get("message"), str),
              what + " is refused with a message")
    status, text = s.request("POST", "/v1/chat/completions", None)
    check(status in (400, 411), "a POST without a body is refused")


def test_client_tokens_are_text(s, token, what):
    """A control token a client spells in a chat message is text there: it cannot end the turn
    or open another. In a raw prompt, which is the client's whole, it is the token."""
    def prompt_tokens(content):
        status, r = s.post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": content}], "temperature": 0, "max_tokens": 1})
        return r["usage"]["prompt_tokens"] if status == 200 else -1
    plain = prompt_tokens("a b")
    spelled = prompt_tokens("a" + token + "b")
    # as the token it would be one more than "a b"; as text it is several pieces
    check(plain > 0 and spelled >= plain + 3,
          f"{what}: {token} in a chat message is text ({spelled} prompt tokens, {plain} without)")
    raw = s.post("/v1/completions", {"prompt": token, "temperature": 0, "max_tokens": 1})[1]
    check(raw["usage"]["prompt_tokens"] == 1, f"{what}: in a raw prompt it is the token")


def inkling_sampled(s):
    """A completion sampled by seed, after the same request before it (the same cache)."""
    s.post("/v1/completions", {"temperature": 0, "prompt": "unrelated", "max_tokens": 1})
    prompt = "<|message_user|><|content_text|>Write a limerick about a compiler.<|end_message|>"
    r = s.post("/v1/completions", {"prompt": prompt, "temperature": 0.8, "top_k": 40, "seed": 5,
                                   "max_tokens": 120})[1]
    return {"text": r["choices"][0]["text"], "tok_s": r.get("timings", {}).get("decode_tok_s", 0)}


def test_inkling(binary):
    s = Server(binary, free_port(), os.environ["RIFOSH_MODEL"], os.environ["RIFOSH_DRAFT"])
    try:
        for test in (test_endpoints, test_connections, test_chat_and_tools, test_stream, test_completions,
                     test_reuse_is_exact, test_errors):
            test(s)
        test_client_tokens_are_text(s, "<|end_message|>", "Inkling")
        drafted_sample = inkling_sampled(s)
    finally:
        code, log = s.stop()
    check(code == 0 and "stopping" in log, "SIGTERM stops the server cleanly")
    plain = Server(binary, free_port(), os.environ["RIFOSH_MODEL"], None)
    try:
        plain_sample = inkling_sampled(plain)
    finally:
        plain_code, _ = plain.stop()
    # sampling drafts too: the sampler picks every token, and a draft is kept where it is the pick
    check(plain_code == 0 and len(drafted_sample["text"]) > 100 and
          drafted_sample["text"] == plain_sample["text"],
          "sampled with a seed, the drafted answer is the plain one: " +
          repr(drafted_sample["text"][:60]))
    generations = [line for line in log.splitlines() if " generated in " in line]
    check(generations and all("(drafted)" in line for line in generations),
          f"with the drafter every generation drafts, sampled or greedy ({len(generations)})")
    print(f"  Inkling sampled: {drafted_sample['tok_s']:.0f} tok/s drafted, "
          f"{plain_sample['tok_s']:.0f} plain")
    if code != 0:
        print(f"the server exited with {code}:\n{log[-4000:]}")
    lines = log.splitlines()
    stamped = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d{3} ")
    unstamped = [line for line in lines if not stamped.match(line)]
    check(lines and not unstamped, "every log line has a timestamp")
    if unstamped:
        print("  without one:", unstamped[:5])
    check(any(" chat: " in line and "generated" in line for line in lines) and
          any(" completion: " in line for line in lines), "chats and completions are logged")
    check(any(" error 400 POST /v1/chat/completions: " in line for line in lines) and
          any(" error 404 POST /v1/nope: " in line for line in lines),
          "errors are logged with the request")


QWEN4_CODE = ("<|im_start|>user\nWrite a Python function that merges two sorted lists. Just the "
              "code.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")


def qwen4_greedy(s):
    """Greedy text a Qwen4 server gives: a completion in one run and in two (30 tokens, then 60
    more from the cache), and a chat answer."""
    greedy = {"temperature": 0}
    whole = s.post("/v1/completions", dict(greedy, prompt=QWEN4_CODE, max_tokens=90))[1]
    s.post("/v1/completions", dict(greedy, prompt="unrelated", max_tokens=1))
    short = s.post("/v1/completions", dict(greedy, prompt=QWEN4_CODE, max_tokens=30))[1]
    text = short["choices"][0]["text"]
    rest = s.post("/v1/completions", dict(greedy, prompt=QWEN4_CODE + text, max_tokens=60))[1]
    msgs = [{"role": "user", "content": "List the planets of the solar system, one a line."}]
    chat = s.post("/v1/chat/completions", dict(greedy, messages=msgs, max_tokens=200,
                                               reasoning_effort="none"))[1]
    answer = chat["choices"][0]["message"]["content"]
    # the reply sent back otherwise than the model wrote it (a client that edits or
    # re-renders it): the snapshot at its header still holds the prompt before it
    edited = msgs + [{"role": "assistant", "content": "In order: " + answer},
                     {"role": "user", "content": "Which of them is the largest?"}]
    follow = s.post("/v1/chat/completions", dict(greedy, messages=edited, max_tokens=60,
                                                 reasoning_effort="none"))[1]
    return {"whole": whole["choices"][0]["text"], "parts": text + rest["choices"][0]["text"],
            "cached": rest["usage"]["prompt_tokens_details"]["cached_tokens"],
            "prompt": rest["usage"]["prompt_tokens"],
            "chat": answer, "timings": chat.get("timings", {}),
            "chat_prompt": chat["usage"]["prompt_tokens"],
            "follow": follow["choices"][0]["message"]["content"],
            "follow_cached": follow["usage"]["prompt_tokens_details"]["cached_tokens"]}


def qwen4_sampled(s):
    """A chat answer sampled as the model's file says (no temperature in the request), by seed."""
    msgs = [{"role": "user", "content": "Write a short poem about the sea, then explain it."}]
    r = s.post("/v1/chat/completions", {"messages": msgs, "seed": 7, "max_tokens": 150})[1]
    message = r["choices"][0]["message"]
    return {"text": message.get("reasoning_content", "") + "|" + (message.get("content") or ""),
            "tok_s": r.get("timings", {}).get("decode_tok_s", 0)}


QWEN4_TALKS = {"a": ["Name three primary colors.", "Which of them is warmest?", "And coolest?"],
               "b": ["What is 2 + 2?", "And times 3?"],
               "c": ["Say hello in French."],
               "d": ["Name a fruit."],
               "e": ["Name a vegetable."]}
# d and e come with the same tools, as an agent's sessions do: Qwen4's first message holds them


def qwen4_talks(s, order):
    """Turns of three conversations in `order` (letters): each turn's answer and usage, by
    conversation and turn."""
    greedy = {"temperature": 0, "max_tokens": 40, "reasoning_effort": "none"}
    msgs = {k: [] for k in QWEN4_TALKS}
    got = {}
    for k in order:
        turn = sum(m["role"] == "user" for m in msgs[k])
        msgs[k].append({"role": "user", "content": QWEN4_TALKS[k][turn]})
        tools = {"tools": TOOLS} if k in "de" else {}
        r = s.post("/v1/chat/completions", dict(greedy, messages=msgs[k], **tools))[1]
        answer = r["choices"][0]["message"]["content"] or ""
        msgs[k].append({"role": "assistant", "content": answer})
        got[k + str(turn + 1)] = {"answer": answer, "prompt": r["usage"]["prompt_tokens"],
                                  "cached": r["usage"]["prompt_tokens_details"]["cached_tokens"]}
    return got


def check_slots(alone, mixed, log):
    """mixed: a, b, c interleaved on a server with 2 slots; alone: a's turns one after another."""
    for t in ("a2", "a3"):
        before = "a" + str(int(t[1]) - 1)
        check(mixed[t]["cached"] >= mixed[before]["prompt"],
              f"Qwen4, 2 slots: {t} goes on from its cache with other conversations between "
              f"({mixed[t]['cached']} of {mixed[t]['prompt']} tokens reused)")
        check(mixed[t]["answer"] == alone[t]["answer"],
              f"Qwen4, 2 slots: and {t}'s answer is the one without them: "
              + repr(mixed[t]["answer"][:50]))
    check(mixed["b2"]["cached"] == 0,
          "Qwen4, 2 slots: c took the slot b had (used longest ago), so b2 starts over")
    check("cache 1, " in log and "cache 0, " in log, "Qwen4: the log names each request's slot")
    e = mixed["e1"]
    check(e["prompt"] - 30 <= e["cached"] < e["prompt"] and "first message" in log,
          f"Qwen4, 2 slots: a new conversation goes on from another's first message (tools) "
          f"({e['cached']} of {e['prompt']} tokens reused)")
    check(e["answer"] == alone["e1"]["answer"] and alone["e1"]["cached"] == 0,
          "Qwen4, 2 slots: and its answer is the one from scratch: " + repr(e["answer"][:40]))


def test_qwen4(binary):
    model, mtp = os.environ["RIFOSH_QWEN4"], os.environ["RIFOSH_QWEN4_MTP"]
    s = Server(binary, free_port(), model, mtp)
    try:
        check(s.get("/v1/models")["data"][0]["meta"]["drafter"], "Qwen4: the drafter is on")
        drafted = qwen4_greedy(s)
        drafted_sample = qwen4_sampled(s)
        alone = qwen4_talks(s, "aaae")
        test_client_tokens_are_text(s, "<|im_end|>", "Qwen4")
    finally:
        code, drafter_log = s.stop()
    check(code == 0, "Qwen4 with the drafter stops cleanly")
    s = Server(binary, free_port(), model, None, slots=2)
    try:
        plain = qwen4_greedy(s)
        plain_sample = qwen4_sampled(s)
        mixed = qwen4_talks(s, "abacabde")
    finally:
        code, log = s.stop()
    check(code == 0, "Qwen4 without the drafter stops cleanly")
    check_slots(alone, mixed, log)
    check(drafted["cached"] >= drafted["prompt"] - 1,
          f"Qwen4: the continued text reuses the cache ({drafted['cached']} of "
          f"{drafted['prompt']} tokens)")
    check(drafted["whole"] == plain["whole"] and drafted["whole"],
          "Qwen4: a drafted completion is the plain one")
    check(drafted["parts"] == plain["parts"] == drafted["whole"],
          "Qwen4: drafted, 30 tokens and 60 more from the cache are the 90 of one plain run")
    check(drafted["chat"] == plain["chat"] and "Neptune" in drafted["chat"],
          "Qwen4: a drafted chat answer is the plain one: " + repr(drafted["chat"][:80]))
    # the snapshot is at the reply's header: the prompt but its last few tokens
    check(plain["chat_prompt"] - 10 <= plain["follow_cached"] < plain["chat_prompt"] and
          drafted["follow_cached"] == plain["follow_cached"],
          f"Qwen4: a reply sent back edited goes back to the snapshot "
          f"({plain['follow_cached']} of the first {plain['chat_prompt']} tokens reused)")
    check(drafted["follow"] == plain["follow"] and "Jupiter" in plain["follow"],
          "Qwen4: and the answer after it, drafted, is the plain one: " + repr(plain["follow"][:60]))
    # sampling drafts too: the sampler picks every token, and a draft is kept where it is the pick
    check(len(drafted_sample["text"]) > 100 and drafted_sample["text"] == plain_sample["text"],
          "Qwen4: sampled with a seed, the drafted answer is the plain one: " +
          repr(drafted_sample["text"][:60]))
    generations = [line for line in drafter_log.splitlines() if " generated in " in line]
    check(generations and all("(drafted)" in line for line in generations),
          f"Qwen4: with the drafter every generation drafts, sampled or greedy ({len(generations)})")
    print(f"  Qwen4 decode: {drafted['timings'].get('decode_tok_s', 0):.0f} tok/s drafted, "
          f"{plain['timings'].get('decode_tok_s', 0):.0f} plain; sampled "
          f"{drafted_sample['tok_s']:.0f} drafted, {plain_sample['tok_s']:.0f} plain")


def test_failed_pass(binary, model):
    """
    A forward pass that fails in the middle of a reply (RIFOSH_FAIL_STEP=3: the third
    single-token pass of every generation): a stream ends with an error, not as a reply that
    finished; a request that is not streamed gets a 500; a reply too short to get there, and
    the server afterwards, are as ever.
    """
    s = Server(binary, free_port(), model, None, env={"RIFOSH_FAIL_STEP": "3"})
    try:
        chat = {"messages": [{"role": "user", "content": "Count from one to twenty."}],
                "temperature": 0, "max_tokens": 40}
        text = {"prompt": "Once upon a time", "temperature": 0, "max_tokens": 40}
        for path, body in (("/v1/chat/completions", chat), ("/v1/completions", text)):
            status, events = s.stream(path, body)
            chunks = [json.loads(e) for e in events if e != "[DONE]"]
            error = chunks[-1].get("error") if chunks else None
            check(status == 200 and len(chunks) > 1 and isinstance(error, dict) and
                  isinstance(error.get("message"), str) and error.get("type") == "server_error",
                  f"{path}: a stream whose pass failed ends with an error: " + repr(events[-2:]))
            check("[DONE]" not in events and
                  all(c["choices"][0]["finish_reason"] is None for c in chunks if c.get("choices")),
                  f"{path}: and neither a finish_reason nor [DONE] says it finished")
            status, r = s.post(path, body)
            check(status == 500 and r.get("error", {}).get("type") == "server_error",
                  f"{path}: not streamed, it is a 500")
        status, r = s.post("/v1/completions", dict(text, max_tokens=3))
        check(status == 200 and r["choices"][0]["finish_reason"] == "length" and
              r["usage"]["completion_tokens"] == 3,
              "a reply that ends before the failing pass is whole")
    finally:
        code, log = s.stop()
    check(code == 0, "the server stops cleanly after failed passes")
    check(sum("the forward pass failed" in line for line in log.splitlines()) >= 4,
          "each failed generation is logged")


OUT_OF_MEMORY = {"error": {"message": "out of memory", "type": "server_error", "code": 500}}


def test_out_of_memory(binary, model):
    """
    A buffer that cannot grow in the middle of a reply (RIFOSH_FAIL_BUFFER=3: one fails at the
    third token of every generation, as without memory): what was built for the client is cut
    short somewhere, so it is not sent. A stream ends with the error as its last event and
    nothing after it; a request that is not streamed gets a 500; either way the connection is
    closed. A reply too short to get there, and the server afterwards, are as ever.
    """
    s = Server(binary, free_port(), model, None, env={"RIFOSH_FAIL_BUFFER": "3"})
    try:
        chat = {"messages": [{"role": "user", "content": "Count from one to twenty."}],
                "temperature": 0, "max_tokens": 40}
        text = {"prompt": "Once upon a time", "temperature": 0, "max_tokens": 40}
        for path, body in (("/v1/chat/completions", chat), ("/v1/completions", text)):
            status, sent = s.request("POST", path, dict(body, stream=True))
            events = [e[len("data: "):] for e in sent.split("\n\n") if e.startswith("data: ")]
            chunks = [json.loads(e) for e in events if e != "[DONE]"]
            check(status == 200 and len(chunks) > 1 and chunks[-1] == OUT_OF_MEMORY and
                  sent.endswith("}\n\n"),
                  f"{path}: a stream that ran out of memory ends with the error, a whole event: " +
                  repr(sent[-90:]))
            check("[DONE]" not in events and len(chunks) <= 4 and
                  all(c["choices"][0]["finish_reason"] is None for c in chunks if c.get("choices")),
                  f"{path}: and nothing after it, neither a finish_reason nor [DONE] "
                  f"({len(chunks)} events)")
            status, r = s.post(path, body)
            check(status == 500 and r == OUT_OF_MEMORY, f"{path}: not streamed, it is a 500")
        port = int(s.base.rsplit(":", 1)[1])
        sock = socket.create_connection(("127.0.0.1", port))
        sock.settimeout(60)
        status, r = exchange(sock, "POST", "/v1/completions", text)
        check(status == 500 and r == OUT_OF_MEMORY and sock.recv(4096) == b"",
              "and the connection is closed, though the client asked to keep it")
        sock.close()
        status, r = s.post("/v1/completions", dict(text, max_tokens=2))
        check(status == 200 and r["choices"][0]["finish_reason"] == "length" and
              r["usage"]["completion_tokens"] == 2,
              "a reply that ends before the buffer fails is whole")
    finally:
        code, log = s.stop()
    check(code == 0, "the server stops cleanly after running out of memory")
    check(sum("out of memory" in line for line in log.splitlines()) >= 5,
          "each reply cut short is logged")


def exchange(sock, method, path, body=None):
    """One request on an open connection: the status and the body, as JSON."""
    data = b"" if body is None else json.dumps(body).encode()
    sock.sendall(f"{method} {path} HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                 f"Content-Length: {len(data)}\r\n\r\n".encode() + data)
    got = b""
    while b"\r\n\r\n" not in got:
        piece = sock.recv(65536)
        if not piece:
            return 0, {}
        got += piece
    head, _, rest = got.partition(b"\r\n\r\n")
    length = int(re.search(rb"(?i)content-length: *(\d+)", head).group(1))
    while len(rest) < length:
        piece = sock.recv(65536)
        if not piece:
            return 0, {}
        rest += piece
    return int(head.split()[1]), json.loads(rest)


def test_request_during_a_generation(binary, model):
    """
    A request that arrives on an idle keep-alive connection while another connection's reply
    is being generated is answered after it, however long its connection had idled by then
    (here the limit is 3 s, RIFOSH_IDLE_SECONDS, and the reply takes longer): HTTP clients pool
    their connections, and send the next request on one that has been waiting.
    """
    s = Server(binary, free_port(), model, None, env={"RIFOSH_IDLE_SECONDS": "3"})
    try:
        port = int(s.base.rsplit(":", 1)[1])
        # two connections the server knows, the busy one first: it is served first in a round
        busy = socket.create_connection(("127.0.0.1", port))
        check(exchange(busy, "GET", "/health")[0] == 200, "the first connection is open")
        waiting = socket.create_connection(("127.0.0.1", port))
        check(exchange(waiting, "GET", "/health")[0] == 200, "and the second")
        waiting.settimeout(60)
        reply = {}

        def generate():
            reply["status"], reply["body"] = exchange(
                busy, "POST", "/v1/completions",
                {"prompt": "Chapter 1\n\nIt was a long", "max_tokens": 400, "temperature": 0})
        long_one = threading.Thread(target=generate)
        long_one.start()
        time.sleep(1.5)
        waiting.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n")
        long_one.join()
        t = reply["body"].get("timings", {})
        took = (t.get("prompt_ms", 0) + t.get("predicted_ms", 0)) / 1000
        check(reply["status"] == 200 and took > 3.5,
              f"the reply took longer than a connection may idle ({took:.1f} s)")
        try:
            got = waiting.recv(4096)
        except OSError as e:
            got = repr(e).encode()
        check(got.startswith(b"HTTP/1.1 200"),
              "a request sent meanwhile on a waiting connection is answered: " + repr(got[:40]))
        waiting.close()
        busy.close()
        idle = socket.create_connection(("127.0.0.1", port))
        idle.settimeout(30)
        start = time.time()
        check(idle.recv(4096) == b"" and 2 < time.time() - start < 8,
              f"a connection that sends nothing is still closed ({time.time() - start:.1f} s)")
        idle.close()
        # a client that takes nothing of its answers holds the others up that long, no longer
        deaf = flood_without_reading(port)
        time.sleep(1)
        start = time.time()
        status, _ = s.request("GET", "/v1/models")
        check(status == 200 and time.time() - start < 10,
              f"a client that stops reading is given up on ({time.time() - start:.1f} s)")
        deaf.close()
    finally:
        code, _ = s.stop()
    check(code == 0, "the server stops cleanly")


def flood_without_reading(port):
    """A connection with thousands of pipelined requests on it, whose answers nobody takes."""
    deaf = socket.socket()
    deaf.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4096)
    deaf.connect(("127.0.0.1", port))
    flood = b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n" * 400000

    def send():
        try:
            deaf.sendall(flood)
        except OSError:
            pass
    threading.Thread(target=send, daemon=True).start()
    return deaf


def test_stops_while_a_client_does_not_read(binary, model):
    """
    SIGTERM stops the server at once though it is in the middle of writing to a client that
    has stopped reading (thousands of pipelined requests whose answers nobody takes).
    """
    s = Server(binary, free_port(), model, None)
    deaf = flood_without_reading(int(s.base.rsplit(":", 1)[1]))
    time.sleep(3)
    start = time.time()
    code, _ = s.stop(timeout=20)
    check(code == 0 and time.time() - start < 10,
          f"SIGTERM stops a server blocked on a client that does not read "
          f"({time.time() - start:.1f} s, exit {code})")
    deaf.close()


def main():
    inkling = "RIFOSH_MODEL" in os.environ and "RIFOSH_DRAFT" in os.environ
    qwen4 = "RIFOSH_QWEN4" in os.environ and "RIFOSH_QWEN4_MTP" in os.environ
    if len(sys.argv) != 2 or not (inkling or qwen4):
        print("skipped: needs RIFOSH_MODEL and RIFOSH_DRAFT, or RIFOSH_QWEN4 and RIFOSH_QWEN4_MTP")
        return 77
    if inkling:
        test_inkling(sys.argv[1])
    if qwen4:
        test_qwen4(sys.argv[1])
    model = os.environ["RIFOSH_MODEL" if inkling else "RIFOSH_QWEN4"]
    for test in (test_failed_pass, test_out_of_memory, test_request_during_a_generation,
                 test_stops_while_a_client_does_not_read):
        test(sys.argv[1], model)
    print(f"{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())

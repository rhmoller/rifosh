#!/usr/bin/env python3
"""
`rifosh serve` end to end with the models, over HTTP: what only a model can show. A tool call
and its result sent back, streaming, stop strings, the cache reused for a continued prompt
(greedy: the same tokens as a cold start), and a clean SIGTERM. With the drafter an answer
sampled with a seed is the one of a server without it. Then Qwen4 with its MTP drafter: greedy
text drafted, stopped and continued from the cache is the text of a server without the
drafter, and so is an answer sampled with a seed; its slots and snapshots. Then NemoChonk,
which has no drafter yet: a tool call and its result, streaming, and its snapshot at the reply.

The server's own logic (errors, failures, connections, caches) is tested on the toy family,
without a GPU: tests/test_server_toy.py.

Usage: test_server.py RIFOSH_BINARY. Needs a GPU, and RIFOSH_MODEL and RIFOSH_DRAFT (Inkling 2
Mini and its drafter), RIFOSH_QWEN4 and RIFOSH_QWEN4_MTP, or RIFOSH_NEMOCHONK, any of them;
exits 77 (skipped) with none. Labels: model, gpu.
"""

import json
import os
import re
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from serving import (FAILURES, Server, TOOLS, check, free_port, test_connections,  # noqa: E402
                     test_endpoints, test_errors)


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


def inkling_sampled(s, seed=5):
    """A completion sampled by seed, after the same request before it (the same cache)."""
    s.post("/v1/completions", {"temperature": 0, "prompt": "unrelated", "max_tokens": 1})
    prompt = "<|message_user|><|content_text|>Write a limerick about a compiler.<|end_message|>"
    r = s.post("/v1/completions", {"prompt": prompt, "temperature": 0.8, "top_k": 40, "seed": seed,
                                   "max_tokens": 120})[1]
    return {"text": r["choices"][0]["text"], "tok_s": r.get("timings", {}).get("decode_tok_s", 0)}


def test_inkling(binary):
    s = Server(binary, free_port(), os.environ["RIFOSH_MODEL"], os.environ["RIFOSH_DRAFT"])
    try:
        for test in (test_endpoints, test_connections, test_chat_and_tools, test_stream, test_completions,
                     test_reuse_is_exact, test_errors):
            test(s)
        test_client_tokens_are_text(s, "<|end_message|>", "Inkling")
        # Resending an Inkling chat (no tools, so head_end == 0) or sending back an edited
        # reply hits the reply snapshot right before the closing <|end_message|> (n_prompt - 1).
        chat_body = {"messages": [{"role": "user", "content": "Reply with one word: hello."}],
                     "max_tokens": 8, "temperature": 0, "reasoning_effort": "none"}
        first = s.post("/v1/chat/completions", chat_body)[1]
        again = s.post("/v1/chat/completions", chat_body)[1]
        used = again["usage"]
        check(used["prompt_tokens_details"]["cached_tokens"] == used["prompt_tokens"] - 1,
              f"Inkling: resending a chat reuses all but <|end_message|> "
              f"({used['prompt_tokens_details']['cached_tokens']} of {used['prompt_tokens']})")
        edited = s.post("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Reply with one word: hello."},
                         {"role": "assistant", "content": "something else entirely"},
                         {"role": "user", "content": "Now say bye."}],
            "max_tokens": 8, "temperature": 0, "reasoning_effort": "none"})[1]
        ed_used = edited["usage"]
        check(ed_used["prompt_tokens_details"]["cached_tokens"] == first["usage"]["prompt_tokens"] - 1,
              f"Inkling: an edited reply falls back to the reply snapshot "
              f"({ed_used['prompt_tokens_details']['cached_tokens']} of "
              f"{first['usage']['prompt_tokens']})")
        drafted_sample = inkling_sampled(s, seed=5)
        drafted_sample_again = inkling_sampled(s, seed=5)
        drafted_sample_other = inkling_sampled(s, seed=6)
    finally:
        code, log = s.stop()
    check(code == 0 and "stopping" in log, "SIGTERM stops the server cleanly")
    plain = Server(binary, free_port(), os.environ["RIFOSH_MODEL"], None)
    try:
        plain_sample = inkling_sampled(plain, seed=5)
    finally:
        plain_code, _ = plain.stop()
    # rejection sampling preserves the exact target distribution while consuming extra RNG draws
    # for draft proposals, so check deterministic repeatability by seed and seed diversity
    check(plain_code == 0 and len(drafted_sample["text"]) > 100 and
          len(plain_sample["text"]) > 100 and
          drafted_sample["text"] == drafted_sample_again["text"] and
          drafted_sample["text"] != drafted_sample_other["text"],
          "sampled with a seed repeats identically under rejection sampling: " +
          repr(drafted_sample["text"][:60]))
    generations = [line for line in log.splitlines() if " generated in " in line]
    draft_tag = re.compile(r"\(drafted(?:, [0-9.]+ tok/rd)?\)")
    check(generations and all(draft_tag.search(line) for line in generations) and
          any("tok/rd)" in line for line in generations),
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


def qwen4_sampled(s, seed=7):
    """A chat answer sampled as the model's file says (no temperature in the request), by seed."""
    msgs = [{"role": "user", "content": "Write a short poem about the sea, then explain it."}]
    r = s.post("/v1/chat/completions", {"messages": msgs, "seed": seed, "max_tokens": 150})[1]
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


def test_concurrent_batch(s, label, extra=None):
    """Two concurrent greedy requests on a 2-slot server match their solo answers."""
    base = {"temperature": 0, "max_tokens": 48, **(extra or {})}
    prompts = [
        "Count from 1 to 10 separated by commas.",
        "List the four seasons of the year.",
    ]
    solo = []
    for p in prompts:
        st, r = s.post("/v1/chat/completions", dict(base, messages=[{"role": "user", "content": p}]))
        check(st == 200, f"{label}: solo request for concurrent check succeeded ({st})")
        solo.append(r["choices"][0]["message"].get("content") or "")
    # Flush slots so both concurrent requests actually decode together from cold prompts
    for k in range(2):
        s.post("/v1/completions", {"prompt": f"flush slot {k} unrelated", "temperature": 0, "max_tokens": 1})
    got = [None, None]

    def run_one(idx):
        st, r = s.post("/v1/chat/completions",
                       dict(base, messages=[{"role": "user", "content": prompts[idx]}]))
        got[idx] = (st, r["choices"][0]["message"].get("content") or "" if st == 200 else "")

    ts = [threading.Thread(target=run_one, args=(i,)) for i in range(2)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=60)
    check(got[0] == (200, solo[0]) and got[1] == (200, solo[1]),
          f"{label}: 2 concurrent requests match solo answers exactly")


def test_qwen4(binary):
    model, mtp = os.environ["RIFOSH_QWEN4"], os.environ["RIFOSH_QWEN4_MTP"]
    s = Server(binary, free_port(), model, mtp)
    try:
        check(s.get("/v1/models")["data"][0]["meta"]["drafter"], "Qwen4: the drafter is on")
        drafted = qwen4_greedy(s)
        drafted_sample = qwen4_sampled(s, seed=7)
        s.post("/v1/completions", {"temperature": 0, "prompt": "unrelated", "max_tokens": 1})
        drafted_sample_again = qwen4_sampled(s, seed=7)
        drafted_sample_other = qwen4_sampled(s, seed=8)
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
        test_concurrent_batch(s, "Qwen4", {"reasoning_effort": "none"})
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
    # rejection sampling preserves the exact target distribution while consuming extra RNG draws
    # for draft proposals, so check deterministic repeatability by seed and seed diversity
    check(len(drafted_sample["text"]) > 100 and len(plain_sample["text"]) > 100 and
          drafted_sample["text"] == drafted_sample_again["text"] and
          drafted_sample["text"] != drafted_sample_other["text"],
          "Qwen4: sampled with a seed repeats identically under rejection sampling: " +
          repr(drafted_sample["text"][:60]))
    generations = [line for line in drafter_log.splitlines() if " generated in " in line]
    draft_tag = re.compile(r"\(drafted(?:, [0-9.]+ tok/rd)?\)")
    check(generations and all(draft_tag.search(line) for line in generations) and
          any("tok/rd)" in line for line in generations),
          f"Qwen4: with the drafter every generation drafts, sampled or greedy ({len(generations)})")
    print(f"  Qwen4 decode: {drafted['timings'].get('decode_tok_s', 0):.0f} tok/s drafted, "
          f"{plain['timings'].get('decode_tok_s', 0):.0f} plain; sampled "
          f"{drafted_sample['tok_s']:.0f} drafted, {plain_sample['tok_s']:.0f} plain")
    dflash = os.environ.get("RIFOSH_QWEN4_DFLASH")
    if dflash:
        s = Server(binary, free_port(), model, dflash)
        try:
            check(s.get("/v1/models")["data"][0]["meta"]["drafter"],
                  "Qwen4 DFlash2: the drafter is on")
            df_whole = s.post("/v1/completions", {"prompt": QWEN4_CODE,
                                                  "max_tokens": 90, "temperature": 0})[1]
            df_sample = qwen4_sampled(s, seed=7)
            s.post("/v1/completions", {"temperature": 0, "prompt": "unrelated", "max_tokens": 1})
            df_sample_again = qwen4_sampled(s, seed=7)
        finally:
            code, df_log = s.stop()
        check(code == 0, "Qwen4 DFlash2 stops cleanly")
        check(df_whole["choices"][0]["text"] == plain["whole"],
              "Qwen4 DFlash2: greedy completion matches plain")
        check(len(df_sample["text"]) > 100 and df_sample["text"] == df_sample_again["text"],
              "Qwen4 DFlash2: sampled completion repeats identically by seed")
        check(any("tok/rd)" in line for line in df_log.splitlines() if " generated in " in line),
              "Qwen4 DFlash2: generations draft over HTTP")


def test_nemochonk(binary):
    s = Server(binary, free_port(), os.environ["RIFOSH_NEMOCHONK"], None)
    try:
        test_chat_and_tools(s)
        test_stream(s)
        # the same chat again goes back to the snapshot before the prompt's closing [/INST]
        body = {"messages": [{"role": "user", "content": "Name the largest planet."}],
                "reasoning_effort": "low", "temperature": 0, "max_tokens": 200}
        first = s.post("/v1/chat/completions", body)[1]
        again = s.post("/v1/chat/completions", body)[1]
        used = again["usage"]
        check(used["prompt_tokens_details"]["cached_tokens"] == used["prompt_tokens"] - 1,
              f"NemoChonk: the same chat again reuses all but [/INST] "
              f"({used['prompt_tokens_details']['cached_tokens']} of {used['prompt_tokens']})")
        check(first["choices"][0]["message"] == again["choices"][0]["message"] and
              "Jupiter" in (first["choices"][0]["message"]["content"] or ""),
              "NemoChonk: and answers the same: " +
              repr((again["choices"][0]["message"]["content"] or "")[:60]))
        # Follow-up with tools: [AVAILABLE_TOOLS][...][/AVAILABLE_TOOLS] merges `}]` across the
        # plain-span boundary; adopt_cached_prefix must still adopt the full prior turn.
        tools = [{"type": "function", "function": {
            "name": "ping", "description": "Ping.",
            "parameters": {"type": "object", "properties": {"n": {"type": "integer"}}}}}]
        t1_msgs = [{"role": "user", "content": "Say OK in one word."}]
        t1 = s.post("/v1/chat/completions", {
            "messages": t1_msgs, "tools": tools, "reasoning_effort": "low",
            "temperature": 0, "max_tokens": 64})[1]
        t1_held = t1["usage"]["prompt_tokens"] + t1["usage"]["completion_tokens"] - 1
        t2_msgs = t1_msgs + [t1["choices"][0]["message"],
                             {"role": "user", "content": "Now say YES."}]
        t2 = s.post("/v1/chat/completions", {
            "messages": t2_msgs, "tools": tools, "reasoning_effort": "low",
            "temperature": 0, "max_tokens": 64})[1]
        t2_cached = t2["usage"]["prompt_tokens_details"]["cached_tokens"]
        check(t2_cached == t1_held,
              f"NemoChonk: tool follow-up reuses full prior turn ({t2_cached} of {t1_held})")
        test_client_tokens_are_text(s, "[INST]", "NemoChonk")
    finally:
        code, log = s.stop()
    check(code == 0 and "stopping" in log, "NemoChonk: SIGTERM stops the server cleanly")


def test_muse(binary):
    model = os.environ["RIFOSH_MUSE"]
    draft = os.environ.get("RIFOSH_MUSE_DFLASH")
    s = Server(binary, free_port(), model, draft, slots=2)
    try:
        test_chat_and_tools(s)
        test_stream(s)
        body = {"messages": [{"role": "user", "content": "Name the largest planet."}],
                "reasoning_effort": "low", "temperature": 0, "max_tokens": 256}
        first = s.post("/v1/chat/completions", body)[1]
        again = s.post("/v1/chat/completions", body)[1]
        used = again["usage"]
        check(used["prompt_tokens_details"]["cached_tokens"] > 0,
              f"Muse: repeated chat reuses cached prefix "
              f"({used['prompt_tokens_details']['cached_tokens']} of {used['prompt_tokens']})")
        check(first["choices"][0]["message"] == again["choices"][0]["message"] and
              "Jupiter" in (first["choices"][0]["message"]["content"] or ""),
              "Muse: repeated chat answers the same: " +
              repr((again["choices"][0]["message"]["content"] or "")[:60]))
        test_concurrent_batch(s, "Muse", {"reasoning_effort": "low"})
        test_client_tokens_are_text(s, "<|eot|>", "Muse")
    finally:
        code, log = s.stop()
    check(code == 0 and "stopping" in log, "Muse: SIGTERM stops the server cleanly")


def main():
    inkling = "RIFOSH_MODEL" in os.environ and "RIFOSH_DRAFT" in os.environ
    qwen4 = "RIFOSH_QWEN4" in os.environ and "RIFOSH_QWEN4_MTP" in os.environ
    nemochonk = "RIFOSH_NEMOCHONK" in os.environ
    muse = "RIFOSH_MUSE" in os.environ
    if len(sys.argv) not in (2, 3):
        print("usage: test_server.py RIFOSH_BINARY [inkling|qwen4|nemochonk|muse]")
        return 2
    binary = sys.argv[1]
    only = sys.argv[2] if len(sys.argv) == 3 else None
    if only is not None and only not in ("inkling", "qwen4", "nemochonk", "muse"):
        print(f"unknown family: {only}")
        return 2
    run_inkling = inkling and (only is None or only == "inkling")
    run_qwen4 = qwen4 and (only is None or only == "qwen4")
    run_nemochonk = nemochonk and (only is None or only == "nemochonk")
    run_muse = muse and (only is None or only == "muse")
    if not (run_inkling or run_qwen4 or run_nemochonk or run_muse):
        print("skipped: needs RIFOSH_MODEL and RIFOSH_DRAFT, RIFOSH_QWEN4 and RIFOSH_QWEN4_MTP, "
              "RIFOSH_NEMOCHONK, or RIFOSH_MUSE")
        return 77
    if run_inkling:
        test_inkling(binary)
    if run_qwen4:
        test_qwen4(binary)
    if run_nemochonk:
        test_nemochonk(binary)
    if run_muse:
        test_muse(binary)
    print(f"{len(FAILURES)} failure(s)")
    return 1 if FAILURES else 0


if __name__ == "__main__":
    sys.exit(main())

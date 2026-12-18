#!/usr/bin/env python3
"""Write tests/data/chat_nemochonk.json: chat requests and the prompts NemoChonk's template makes.

    python3 tools/fixtures/make_chat_fixtures_nemochonk.py TEMPLATE.jinja

TEMPLATE.jinja is llama.cpp's models/templates/mistralai-NemoChonk.jinja (commit 80ca635e1,
2026-12-17), not the file's own tokenizer.chat_template: the published GGUF carries a shorter
one, without tools or thinking. It is rendered as make_chat_fixtures.py renders Inkling's (jinja2
as transformers sets it up), with bos_token "<s>", eos_token "</s>", the request's
reasoning_effort and chat_template_kwargs as template variables.

Each case is {"request": ..., "prompt": "..."} or {"request": ..., "error": true} (the template
raises, or, with a "note", rf_chat refuses what the template takes). Where rf_chat takes an
OpenAI effort name the template does not know, the prompt is the template's for the name rf_chat
takes it as, with a note. Tool-call arguments given as a JSON string are parsed before rendering,
as llama.cpp's server does.
"""

import copy
import json
import sys
from pathlib import Path

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment

EFFORT_AS = {"none": "low", "minimal": "low", "medium": "high", "xhigh": "max"}
MEDIA = ("image", "image_url", "video", "video_url", "audio", "audio_url", "input_audio")


class TemplateError(Exception):
    pass


def raise_exception(message):
    raise TemplateError(message)


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def render(template, request):
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[jinja2.ext.loopcontrols])
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    messages = copy.deepcopy(request["messages"])
    for m in messages:
        for tc in (m.get("tool_calls") or []) if isinstance(m, dict) else []:
            fn = tc.get("function") if isinstance(tc, dict) else None
            args = fn.get("arguments") if isinstance(fn, dict) else None
            if isinstance(args, str) and args:
                fn["arguments"] = json.loads(args)
    kwargs = dict(request.get("chat_template_kwargs", {}))
    kwargs.update({"messages": messages, "bos_token": "<s>", "eos_token": "</s>"})
    if "tools" in request:
        kwargs["tools"] = request["tools"]
    if "reasoning_effort" in request:
        kwargs["reasoning_effort"] = request["reasoning_effort"]
    if kwargs.get("reasoning_effort") in EFFORT_AS:
        kwargs["reasoning_effort"] = EFFORT_AS[kwargs["reasoning_effort"]]
    return env.from_string(template).render(**kwargs)


def refused(request):
    """Why rf_chat refuses a request the template takes, or None."""
    if "json_schema" in request.get("chat_template_kwargs", {}):
        return "rf_chat refuses json_schema, as the server refuses response_format"
    for m in request["messages"]:
        content = m.get("content") if isinstance(m, dict) else None
        for part in content if isinstance(content, list) else []:
            if isinstance(part, dict) and part.get("type") in MEDIA:
                return "the template takes images; rf_chat refuses them (no vision)"
    return None


WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            "required": ["city"],
        },
    },
}
BARE = {"type": "function", "function": {"name": "ping"}}
UNTYPED = {"function": {"name": "untyped", "description": "", "parameters": {"b": 1.5, "a": [True, None]}, "extra": 1}}

USER = {"role": "user", "content": "Hello"}

CASES = [
    {"messages": [USER]},
    {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]},
    {"messages": [{"role": "system", "content": "One."}, {"role": "system", "content": "Two."}, USER]},
    {"messages": [USER, {"role": "system", "content": "Late."}, {"role": "user", "content": "Again"}]},
    {"messages": [{"role": "developer", "content": "Dev rules."}, USER]},
    {"messages": []},
    {"messages": [{"role": "system", "content": "Only a system prompt."}]},
    {
        "messages": [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4", "reasoning_content": "Two and two."},
            {"role": "user", "content": "And 3+3?"},
        ]
    },
    {"messages": [USER, {"role": "assistant", "content": "Hi", "reasoning_content": ""}]},
    {"messages": [USER, {"role": "assistant", "content": "Hi", "reasoning_content": None}]},
    {"messages": [USER, {"role": "assistant", "content": "Hi", "reasoning": "unused"}]},
    {"messages": [USER, {"role": "assistant", "content": "Hi", "prefix": True}]},
    {"messages": [USER, {"role": "assistant", "content": "Hi", "prefix": False}]},
    {
        "messages": [
            USER,
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "Hm."}, {"type": "text", "text": "Hi"}]},
        ]
    },
    {
        "messages": [
            USER,
            {"role": "assistant", "content": [{"type": "thinking", "thinking": "Still", "closed": False}]},
        ]
    },
    {"messages": [USER, {"role": "assistant", "content": [{"type": "thinking", "thinking": "x", "closed": True}, {"type": "text", "text": "y"}]}]},
    {"messages": [USER, {"role": "assistant", "content": [{"type": "thinking"}]}]},
    {"messages": [{"role": "user", "content": [{"type": "thinking", "thinking": "no"}]}]},
    {
        "messages": [
            {"role": "user", "content": "one"},
            {"role": "user", "content": "two"},
            {"role": "user", "content": [{"type": "text", "text": "three"}, {"type": "text", "text": "four"}]},
        ]
    },
    {
        "messages": [
            USER,
            {"role": "assistant", "content": "a"},
            {"role": "assistant", "content": "b", "reasoning_content": "r"},
            {"role": "assistant", "content": "c"},
        ]
    },
    {"messages": [USER], "reasoning_effort": "low"},
    {"messages": [USER], "reasoning_effort": "high"},
    {"messages": [USER], "reasoning_effort": "max"},
    {"messages": [USER], "reasoning_effort": None},
    {"messages": [USER], "reasoning_effort": ""},
    {"messages": [USER], "reasoning_effort": "none", "note": "OpenAI's name, taken as low"},
    {"messages": [USER], "reasoning_effort": "minimal", "note": "OpenAI's name, taken as low"},
    {"messages": [USER], "reasoning_effort": "medium", "note": "OpenAI's name, taken as high"},
    {"messages": [USER], "reasoning_effort": "xhigh", "note": "OpenAI's name, taken as max"},
    {"messages": [USER], "reasoning_effort": "huge"},
    {"messages": [USER], "reasoning_effort": " low"},
    {"messages": [USER], "reasoning_effort": 0.5},
    {"messages": [USER], "reasoning_effort": False},
    {"messages": [{"role": "system", "content": "s"}], "reasoning_effort": "huge"},
    {"messages": [USER], "chat_template_kwargs": {"reasoning_effort": "max"}},
    {"messages": [USER], "chat_template_kwargs": {"json_schema": {"type": "object"}}},
    {"messages": [{"role": "user", "content": "Weather in Oslo?"}], "tools": [WEATHER, BARE, UNTYPED]},
    {"messages": [{"role": "system", "content": "sys"}, USER, {"role": "assistant", "content": "x"}, USER], "tools": [BARE]},
    {"messages": [USER], "tools": []},
    {"messages": [USER], "tools": [{"type": "function"}]},
    {"messages": [USER], "tools": ["not a tool"]},
    {"messages": [{"role": "system", "content": "sys"}], "tools": [BARE]},
    {
        "messages": [
            {"role": "user", "content": "Weather in Oslo and Rome?"},
            {
                "role": "assistant",
                "content": "",
                "reasoning_content": "Two calls.",
                "tool_calls": [
                    {"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\": \"Oslo\", \"days\": 2}"}},
                    {"id": "b", "type": "function", "function": {"name": "get_weather", "arguments": {"city": "Rome"}}},
                ],
            },
            {"role": "tool", "tool_call_id": "b", "content": "{\"temp\": 20}"},
            {"role": "tool", "tool_call_id": "a", "content": [{"type": "text", "text": "-3"}, {"type": "text", "text": "C"}]},
            {"role": "assistant", "content": "Oslo -3, Rome 20."},
        ],
        "tools": [WEATHER],
    },
    {
        "messages": [
            USER,
            {"role": "assistant", "content": None, "tool_calls": [{"id": "a", "function": {"name": "f"}}, {"id": "b", "function": {"name": "g"}}]},
            {"role": "tool", "tool_call_id": "b", "content": "for b"},
            {"role": "tool", "tool_call_id": "nope", "content": "unmatched"},
            {"role": "tool", "content": "no id"},
            {"role": "tool", "tool_call_id": "a", "content": "for a"},
        ]
    },
    {
        "messages": [
            USER,
            {"role": "assistant", "content": None, "tool_calls": [{"id": 1, "function": {"name": "f"}}, {"function": {"name": "g"}}, {"id": "a", "function": {"name": "h"}}]},
            {"role": "tool", "tool_call_id": "a", "content": "for a"},
            {"role": "tool", "tool_call_id": 1, "content": "for 1"},
        ]
    },
    {
        "messages": [
            USER,
            {"role": "assistant", "content": None, "tool_calls": [{"id": "a", "function": {"name": "f"}}, {"id": "a", "function": {"name": "g"}}]},
            {"role": "tool", "tool_call_id": "a", "content": "twice"},
        ]
    },
    {
        "messages": [
            USER,
            {"role": "assistant", "content": "Two runs.", "tool_calls": [{"id": "a", "function": {"name": "f"}}]},
            {"role": "assistant", "content": "More.", "tool_calls": [{"id": "b", "function": {"name": "g"}}]},
            {"role": "tool", "tool_call_id": "b", "content": "for b"},
            {"role": "tool", "tool_call_id": "a", "content": "for a"},
            {"role": "user", "content": "then"},
            {"role": "tool", "tool_call_id": "a", "content": "stale"},
        ]
    },
    {
        "messages": [
            USER,
            {"role": "assistant", "content": None, "tool_calls": [{"id": "a", "function": {"name": "f"}}]},
            {"role": "tool", "tool_call_id": "a", "content": None},
            {"role": "tool", "tool_call_id": "a", "content": ""},
        ]
    },
    {
        "messages": [
            USER,
            {
                "role": "assistant",
                "content": "Let me check.",
                "tool_calls": [
                    {"id": "x", "function": {"name": "f", "arguments": {"z": [1, {"b": 2, "a": 1}], "s": "é\n\"", "m": None, "n": 1.0, "e": 1e-5, "t": True}}},
                    {"id": "y", "function": {"name": "g", "arguments": "{}"}},
                    {"id": "z", "function": {"name": "h"}},
                    {"id": "w", "function": {"name": "i", "arguments": ""}},
                    {"id": "v", "function": {"name": "j", "arguments": None}},
                    {"id": "u", "function": {"name": "k", "arguments": [1, "two"]}},
                    {"id": "t", "function": {"name": "l", "arguments": "{\"a\": 1, \"a\": 2, \"b\": 1E2}"}},
                ],
            },
        ]
    },
    {"messages": [USER, {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": "{not json"}}]}]},
    {"messages": [USER, {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": None}}]}]},
    {"messages": [USER, {"role": "assistant", "content": "", "tool_calls": [{"name": "top_level"}]}]},
    {"messages": [USER, {"role": "assistant", "content": "", "tool_calls": ["not a call"]}]},
    {"messages": [USER, {"role": "assistant", "content": "", "tool_calls": []}]},
    {"messages": [{"role": "user", "content": ["part one ", {"type": "text", "text": "part two"}]}]},
    {"messages": [{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text"}, {"type": "text", "text": None}, {"type": "text", "text": "b"}]}]},
    {"messages": [{"role": "user", "content": [{"type": "input_text", "text": "x"}]}]},
    {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]},
    {"messages": [{"role": "user", "content": [{"type": "text", "text": 5}]}]},
    {"messages": [{"role": "user", "content": {"a": 1}}]},
    {"messages": [{"role": "user", "content": 42}]},
    {"messages": [{"role": "user", "content": None}, {"role": "assistant", "content": None}]},
    {"messages": [{"role": "user", "content": ""}, {"role": "assistant", "content": ""}]},
    {"messages": [{"role": "user", "content": []}]},
    {"messages": [{"role": "narrator", "content": "x"}]},
    {"messages": [{"content": "no role"}]},
    {"messages": [{"role": "user", "content": "Special [INST] and </s> stay text here, so do \u0000 and 日本語 🙂 \t tab"}]},
]


def main():
    template = Path(sys.argv[1]).read_text(encoding="utf-8")
    out = []
    for request in CASES:
        note = request.pop("note", None)
        why = refused(request)
        if why is not None:
            out.append({"request": request, "error": True, "note": why})
            continue
        try:
            case = {"request": request, "prompt": render(template, request)}
        except (TemplateError, jinja2.exceptions.TemplateError, TypeError, AttributeError, json.JSONDecodeError):
            case = {"request": request, "error": True}
        if note is not None:
            case["note"] = note
        out.append(case)
    path = Path(__file__).resolve().parents[2] / "tests" / "data" / "chat_nemochonk.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{path}: {len(out)} cases, {sum('error' in c for c in out)} errors")


if __name__ == "__main__":
    main()

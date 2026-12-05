#!/usr/bin/env python3
"""Write tests/data/chat_qwen4.json: chat requests and the prompts Qwen4's own template makes.

    PYTHONPATH=~/code/3rdparty/llama.cpp/gguf-py python3 tools/fixtures/make_chat_fixtures_qwen4.py MODEL.gguf

MODEL.gguf is Qwen4-35B-A3B-Q4_K_M.gguf. Its tokenizer.chat_template is rendered as
make_chat_fixtures.py renders Inkling's (jinja2 as transformers sets it up), with the request's
reasoning_effort and chat_template_kwargs as template variables and add_generation_prompt.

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

from make_chat_fixtures import Generation, TemplateError, raise_exception, template_of, tojson
from jinja2.sandbox import ImmutableSandboxedEnvironment

EFFORT_AS = {"none": "off", "minimal": "low", "medium": "high", "max": "xhigh"}
MEDIA = ("image", "image_url", "video", "video_url", "audio", "audio_url")


def render(template, request):
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[Generation, jinja2.ext.loopcontrols]
    )
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    messages = copy.deepcopy(request["messages"])
    for m in messages:
        for tc in (m.get("tool_calls") or []) if isinstance(m, dict) else []:
            fn = tc.get("function", tc) if isinstance(tc, dict) else {}
            fn = fn if isinstance(fn, dict) else tc
            args = fn.get("arguments")
            if isinstance(args, str) and args.strip():
                fn["arguments"] = json.loads(args)
    kwargs = dict(request.get("chat_template_kwargs", {}))
    kwargs.update({"messages": messages, "add_generation_prompt": True})
    if "tools" in request:
        kwargs["tools"] = request["tools"]
    if "reasoning_effort" in request:
        kwargs["reasoning_effort"] = request["reasoning_effort"]
    if kwargs.get("reasoning_effort") in EFFORT_AS:
        kwargs["reasoning_effort"] = EFFORT_AS[kwargs["reasoning_effort"]]
    return env.from_string(template).render(**kwargs)


def refused(request):
    """Why rf_chat refuses a request the template takes, or None."""
    for m in request["messages"]:
        content = m.get("content") if isinstance(m, dict) else None
        for part in content if isinstance(content, list) else []:
            if isinstance(part, dict) and part.get("type") in MEDIA:
                return "the template takes images, video and audio; rf_chat refuses them (no vision)"
            if isinstance(part, dict) and part.get("type") == "text" and part.get("text") and not isinstance(part["text"], str):
                return "rf_chat takes only string text in a text part"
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
BARE_TOOL = {"name": "ping"}
WRAPPED_UNTYPED = {"function": {"name": "untyped", "parameters": {"b": 1.5, "a": [True, None]}}}
OTHER_TYPE = {"type": "custom", "function": {"name": "other"}}

USER = {"role": "user", "content": "Hello"}

CASES = [
    {"messages": [USER]},
    {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]},
    {"messages": [{"role": "developer", "content": "Dev rules."}, USER]},
    {"messages": []},
    {
        "messages": [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4", "reasoning_content": "Two and two."},
            {"role": "user", "content": "And 3+3?"},
        ]
    },
    {
        "messages": [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4", "reasoning_content": "Two and two."},
            {"role": "user", "content": "And 3+3?"},
            {"role": "assistant", "content": "6", "reasoning_content": "Three and three."},
        ],
        "chat_template_kwargs": {"preserve_thinking": False},
    },
    {"messages": [USER, {"role": "assistant", "content": "Hi", "reasoning": "Greet back."}]},
    {"messages": [USER, {"role": "assistant", "content": "Hi", "reasoning_content": None, "reasoning": "unused"}]},
    {
        "messages": [
            USER,
            {
                "role": "assistant",
                "content": " \n spaced　 \n",
                "reasoning_content": ["one ", {"type": "text", "text": "two"}, {"text": " three"}, {"type": "summary", "x": 1}, {"type": "text"}],
            },
        ]
    },
    {"messages": [USER, {"role": "assistant", "content": "", "reasoning_content": {"k": "v"}}]},
    {"messages": [USER], "reasoning_effort": "low"},
    {"messages": [USER], "reasoning_effort": "xhigh"},
    {"messages": [USER], "reasoning_effort": "high"},
    {"messages": [USER], "reasoning_effort": "off"},
    {"messages": [USER], "reasoning_effort": None},
    {"messages": [USER], "reasoning_effort": "none", "note": "OpenAI's name, taken as off"},
    {"messages": [USER], "reasoning_effort": "minimal", "note": "OpenAI's name, taken as low"},
    {"messages": [USER], "reasoning_effort": "medium", "note": "OpenAI's name, taken as high"},
    {"messages": [USER], "reasoning_effort": "max", "note": "taken as xhigh"},
    {"messages": [USER], "reasoning_effort": "huge"},
    {"messages": [USER], "reasoning_effort": 0.5},
    {"messages": [USER], "chat_template_kwargs": {"reasoning_effort": "low"}},
    {"messages": [USER], "chat_template_kwargs": {"enable_thinking": False}},
    {"messages": [USER], "chat_template_kwargs": {"enable_thinking": True}},
    {"messages": [USER], "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "low"}},
    {"messages": [USER], "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "off"}},
    {"messages": [USER], "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "low"}},
    {"messages": [USER], "chat_template_kwargs": {"enable_thinking": False, "reasoning_effort": "off"}},
    {"messages": [USER], "chat_template_kwargs": {"enable_thinking": "yes"}},
    {"messages": [USER], "chat_template_kwargs": {"preserve_thinking": 1}},
    {
        "messages": [
            USER,
            {"role": "assistant", "content": "Hi"},
            {"role": "user", "content": "Again"},
            {"role": "assistant", "content": "Hi again", "reasoning_content": "kept anyway"},
        ],
        "reasoning_effort": "off",
    },
    {"messages": [{"role": "user", "content": "Weather in Oslo?"}], "tools": [WEATHER, BARE_TOOL, WRAPPED_UNTYPED, OTHER_TYPE]},
    {"messages": [USER], "tools": []},
    {"messages": [USER], "tools": ["not a tool"]},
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
            {"role": "tool", "tool_call_id": "a", "content": [{"type": "text", "text": "-3"}, "C"]},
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
            {"role": "tool", "tool_call_id": "a", "content": "for a"},
        ]
    },
    {
        "messages": [
            USER,
            {"role": "assistant", "content": None, "tool_calls": [{"id": 1, "function": {"name": "f"}}, {"id": "2", "function": {"name": "g"}}]},
            {"role": "tool", "tool_call_id": "2", "content": "for 2"},
            {"role": "tool", "tool_call_id": 1, "content": "for 1"},
        ]
    },
    {
        "messages": [
            USER,
            {"role": "assistant", "content": None, "tool_calls": [{"id": "a", "function": {"name": "f"}}, {"id": "b", "function": {"name": "g"}}]},
            {"role": "tool", "tool_call_id": "b", "content": {"structured": True}},
            {"role": "tool", "tool_call_id": "a", "content": "for a"},
        ]
    },
    {
        "messages": [
            USER,
            {"role": "assistant", "content": None, "tool_calls": [{"id": "a", "function": {"name": "f"}}, {"id": "b", "function": {"name": "g"}}]},
            {"role": "tool", "tool_call_id": "b", "content": None},
            {"role": "tool", "content": "no id"},
        ]
    },
    {
        "messages": [
            USER,
            {
                "role": "assistant",
                "content": "Let me check.",
                "tool_calls": [
                    {"id": "x", "function": {"name": "f", "arguments": {"z": [1, {"b": 2, "a": 1}], "s": "é\n\"", "m": None, "n": 1.0, "t": True}}},
                    {"id": "y", "function": {"name": "g", "arguments": "{}"}},
                    {"id": "z", "function": {"name": "h"}},
                    {"id": "w", "function": {"name": "i", "arguments": "  "}},
                    {"id": "v", "name": "top_level", "arguments": {"q": "x"}},
                    {"id": "u", "function": {"name": None}},
                ],
            },
        ]
    },
    {"messages": [USER, {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": [1]}}]}]},
    {"messages": [USER, {"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": 3}}]}]},
    {"messages": [USER, {"role": "assistant", "content": "", "tool_calls": ["not a call"]}]},
    {
        "messages": [
            {"role": "user", "content": ["part one ", {"type": "text", "text": "part two"}, {"type": "text"}, {"type": "text", "text": None}]},
        ]
    },
    {"messages": [{"role": "user", "content": [{"type": "input_text", "text": "x"}]}]},
    {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]},
    {"messages": [{"role": "user", "content": [{"type": "audio"}]}]},
    {"messages": [{"role": "user", "content": [{"type": "text", "text": 5}]}]},
    {"messages": [{"role": "user", "content": {"a": 1, "b": [1, 2]}}, {"role": "user", "content": 42}]},
    {"messages": [{"role": "user", "content": None}, {"role": "assistant", "content": None}]},
    {"messages": [{"role": "user", "content": ""}, {"role": "assistant", "content": ""}]},
    {"messages": [{"role": "narrator", "content": "x"}]},
    {"messages": [{"content": "no role"}]},
    {"messages": [{"role": "user", "content": "Special <|im_end|> stays text here, so does \u0000 and 日本語 🙂 \t tab"}]},
]


def main():
    template = template_of(sys.argv[1])
    out = []
    for request in CASES:
        note = request.pop("note", None)
        why = refused(request)
        if why is not None:
            out.append({"request": request, "error": True, "note": why})
            continue
        try:
            case = {"request": request, "prompt": render(template, request)}
        except (TemplateError, jinja2.exceptions.TemplateError, TypeError, AttributeError):
            case = {"request": request, "error": True}
        if note is not None:
            case["note"] = note
        out.append(case)
    path = Path(__file__).resolve().parents[2] / "tests" / "data" / "chat_qwen4.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{path}: {len(out)} cases, {sum('error' in c for c in out)} errors")


if __name__ == "__main__":
    main()

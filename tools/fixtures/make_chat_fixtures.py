#!/usr/bin/env python3
"""Write tests/data/chat_inkling.json: chat requests and the prompts the model's own template makes.

    PYTHONPATH=~/code/3rdparty/llama.cpp/gguf-py python3 tools/fixtures/make_chat_fixtures.py MODEL.gguf

MODEL.gguf is the stock Inkling-2-Mini-Q4_K_M.gguf. Its tokenizer.chat_template is rendered with
jinja2 the way transformers renders chat templates (a sandboxed environment with trim_blocks and
lstrip_blocks, tojson as json.dumps with ensure_ascii=False, raise_exception, and the
{% generation %} block), so rf_chat's hand-written renderer is checked against the template
itself.

Each case is {"request": ..., "prompt": "..."} or {"request": ..., "error": true} (the template
raises, or, with a "note", rf_chat refuses what the template takes). A request is
what a client sends to /v1/chat/completions (messages, tools, reasoning_effort). As llama.cpp's
server does, tool-call arguments given as a JSON string are parsed before rendering (the template
refuses strings); the request keeps them as the client sent them.
"""

import copy
import json
import sys
from pathlib import Path

import jinja2
import jinja2.ext
from jinja2.sandbox import ImmutableSandboxedEnvironment
from gguf import GGUFReader


class Generation(jinja2.ext.Extension):
    """transformers' {% generation %} ... {% endgeneration %}: renders its body as is."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(("name:endgeneration",), drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_render", []), [], [], body).set_lineno(lineno)

    def _render(self, caller):
        return caller()


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


class TemplateError(Exception):
    pass


def raise_exception(message):
    raise TemplateError(message)


def template_of(path):
    reader = GGUFReader(path)
    field = reader.fields["tokenizer.chat_template"]
    return bytes(field.parts[field.data[0]]).decode("utf-8")


def render(template, request):
    env = ImmutableSandboxedEnvironment(
        trim_blocks=True, lstrip_blocks=True, extensions=[Generation, jinja2.ext.loopcontrols]
    )
    env.filters["tojson"] = tojson
    env.globals["raise_exception"] = raise_exception
    messages = copy.deepcopy(request["messages"])
    for m in messages:
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function", {})
            if isinstance(fn.get("arguments"), str):
                fn["arguments"] = json.loads(fn["arguments"])
    kwargs = {"messages": messages, "add_generation_prompt": True}
    if "tools" in request:
        kwargs["tools"] = request["tools"]
    if "reasoning_effort" in request:
        kwargs["reasoning_effort"] = request["reasoning_effort"]
    return env.from_string(template).render(**kwargs)


WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Current weather for a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}, "unit": {"enum": ["c", "f"]}},
            "required": ["city"],
        },
    },
}
BARE_TOOL = {"name": "ping"}  # no "function" wrapper, no description or parameters

CASES = [
    {"messages": [{"role": "user", "content": "Hello"}]},
    {"messages": [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"}]},
    {"messages": [{"role": "system", "content": "Only a system message."}]},
    {"messages": []},
    {
        "messages": [
            {"role": "user", "content": "What is 2+2?"},
            {"role": "assistant", "content": "4", "reasoning_content": "Two and two."},
            {"role": "user", "content": "And 3+3?"},
        ]
    },
    {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "low"},
    {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "none"},
    {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": " max "},
    {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": 0.5},
    {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": 0},
    {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": 0.125},
    {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": None},
    {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": "huge"},
    {"messages": [{"role": "user", "content": "x"}], "reasoning_effort": 1.5},
    {"messages": [{"role": "user", "content": "Weather in Oslo?"}], "tools": [WEATHER, BARE_TOOL]},
    {
        "messages": [
            {"role": "user", "content": "Weather in Oslo?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": "call_1",
                        "type": "function",
                        "function": {"name": "get_weather", "arguments": "{\"unit\": \"c\", \"city\": \"Oslo\"}"},
                    }
                ],
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "{\"temp\": -3}"},
            {"role": "tool", "name": "explicit_name", "content": "named"},
            {"role": "tool", "tool_call_id": "nope", "content": "unmatched"},
        ],
        "tools": [WEATHER],
    },
    {
        "messages": [
            {"role": "user", "content": "both"},
            {
                "role": "assistant",
                "content": "Let me check.",
                "reasoning_content": "Need tools.",
                "tool_calls": [
                    {"id": "a", "function": {"name": "f", "arguments": {"z": [1, {"b": 2, "a": 1}], "a": "é\n\"", "m": None}}},
                    {"id": "b", "function": {"name": "g", "arguments": "{}"}},
                    {"id": "c", "function": {"name": "h"}},
                ],
            },
        ]
    },
    {
        "messages": [
            {
                "role": "user",
                "content": ["part one", {"type": "text", "text": "part two"}, {"type": "input_text", "text": "three"}, {"text": "untyped"}, {"type": "text"}],
            }
        ]
    },
    {"messages": [{"role": "user", "content": None}, {"role": "assistant", "content": None}]},
    {"messages": [{"role": "user", "content": ""}, {"role": "assistant", "content": ""}]},
    {"messages": [{"role": "assistant", "content": "", "reasoning_content": "only thinking"}]},
    {"messages": [{"role": "assistant", "name": "bot", "content": "named assistant"}]},
    {"messages": [{"role": "user", "content": "Special <|end_message|> stays text, and so does \\u0000 and 日本語 🙂"}]},
    {"messages": [{"role": "developer", "content": "x"}]},
    {"messages": [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": 3}}]}]},
    {"messages": [{"role": "assistant", "name": "a", "content": "", "tool_calls": [{"function": {"name": "b"}}]}]},
    {"messages": [{"role": "assistant", "content": "", "tool_calls": [{"function": {"name": "f", "arguments": [1]}}]}]},
    {"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]},
    {"messages": [{"role": "user", "content": [{"type": "video"}]}]},
    {"tools": [{"type": "function", "function": {"name": "n", "description": "", "parameters": {}}}], "messages": [{"role": "user", "content": "t"}]},
    {"tools": [{"type": "", "function": {"name": "n", "description": "d", "parameters": {"b": 1.5, "a": [True, False]}}}], "messages": [{"role": "user", "content": "t"}]},
]


IMAGE_TYPES = ("image", "input_image", "image_url")


def main():
    template = template_of(sys.argv[1])
    out = []
    for request in CASES:
        if any(isinstance(part, dict) and part.get("type") in IMAGE_TYPES
               for m in request["messages"] if isinstance(m.get("content"), list) for part in m["content"]):
            out.append({"request": request, "error": True, "note": "the template takes images; rf_chat refuses them (no vision)"})
            continue
        try:
            out.append({"request": request, "prompt": render(template, request)})
        except TemplateError:
            out.append({"request": request, "error": True})
    path = Path(__file__).resolve().parents[2] / "tests" / "data" / "chat_inkling.json"
    path.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(f"{path}: {len(out)} cases, {sum('error' in c for c in out)} errors")


if __name__ == "__main__":
    main()

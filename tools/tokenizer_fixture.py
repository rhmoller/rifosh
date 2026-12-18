#!/usr/bin/env python3
"""Writes tests/data/tokenizer_llama.bin: texts and llama.cpp's tokens for them.

Each text goes through llama.cpp's own llama-tokenize (--no-escape, so the bytes are taken
as they are; --no-bos), with special tokens parsed, and for the texts that hold special tokens also
without. tests/model/test_tokenizer_llama.c checks that rf_tokenize gives the same ids.

    tools/tokenizer_fixture.py LLAMA_TOKENIZE MODEL.gguf > tests/data/tokenizer_llama.bin
    tools/tokenizer_fixture.py LLAMA_TOKENIZE QWEN4.gguf qwen4 > tests/data/tokenizer_qwen4.bin
    tools/tokenizer_fixture.py LLAMA_TOKENIZE NEMOCHONK.gguf nemochonk \
        > tests/data/tokenizer_nemochonk.bin

The third argument picks the model's special tokens for the cases that use them (inkling, the
default, qwen4 or nemochonk); the other texts are the same for all, but for the extra cases
of a flavor (EXTRA), which come last. For NemoChonk give the first of its two files (the
tokenizer is in it) and a llama.cpp from 2026-12-17 on (tekken-num3). Qwen4 needs a llama.cpp that knows
its pre-tokenizer (upstream master from 2026-12, not the inkling2 branch).

The texts: hand-written cases for the pre-tokenizer's corners (letter case, contractions,
digits, whitespace runs, scripts, combining marks, emoji, invalid UTF-8, special tokens),
seeded random mixes of them, random bytes, and the start of two real files (prose, code).
Format, little-endian: "RFTK", u32 count, then per case u32 flags (1: special tokens
parsed), u32 text bytes, the text, u32 ids, the ids (i32).
"""

import os
import random
import struct
import subprocess
import sys
import tempfile

HAND = {
    "ascii": "Hello, world! The quick brown fox jumps over the lazy dog. I'm sure they'll "
             "say we've done it; she'd agree.\n",
    "caps": "HELLO World HTTPServer getHTTPResponse XMLHttpRequest iPhone McDONALD'S DON'T "
            "I'M WE'LL THEY'RE O'Neil\n",
    "contractions": "don't DON'T Don'T it's IT'S we're WE'RE you've I'd 'tis rock'n'roll "
                    "ma'am y'all 'S 'll\n",
    "numbers": "1 12 123 1234 12345 123456 3.14159 1,000,000 2026-12-04 0x1F 1e10 "
               "\u0661\u0662\u0663\u0664 \u2153 \u00b2 12abc abc12\n",
    "spaces": "a  b   c    d\t\te \t f\n\ng\r\nh\r\n\r\ni   \n  j \n\n\n   k\u00a0l\u3000m"
              "\u2003n \u2028o\u0085p    \n",
    "trailing_spaces": "end with spaces   ",
    "trailing_newlines": "line\n\n\n",
    "leading": "   leading spaces",
    "python": "def f(x):\n    return [i**2 for i in range(x) if i % 2 == 0]  # comment\n\n"
              "class A(B):\n\tpass\n",
    "cjk": "\u65e5\u672c\u8a9e\u306e\u30c6\u30ad\u30b9\u30c8\u3067\u3059\u3002\u4e2d\u6587"
           "\u6587\u672c\uff0c\u5305\u62ec\u6807\u70b9\u7b26\u53f7\uff01\ud55c\uad6d\uc5b4 "
           "\ud14d\uc2a4\ud2b8\uc785\ub2c8\ub2e4. \u30ab\u30bf\u30ab\u30ca \u3072\u3089"
           "\u304c\u306a\n",
    "arabic_hebrew": "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644"
                     "\u0645\u060c \u0647\u0630\u0627 \u0646\u0635. \u05e9\u05dc\u05d5"
                     "\u05dd \u05e2\u05d5\u05dc\u05dd\n",
    "indic_thai": "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f"
                  "\u093e\u0964 \u0ba4\u0bae\u0bbf\u0bb4\u0bcd \u0e20\u0e32\u0e29\u0e32"
                  "\u0e44\u0e17\u0e22\n",
    "cyrillic_greek_latin": "\u041f\u0440\u0438\u0432\u0435\u0442, \u041c\u0418\u0420! "
                            "\u0395\u03bb\u03bb\u03b7\u03bd\u03b9\u03ba\u03ac \u039a\u0395"
                            "\u0399\u039c\u0395\u039d\u039f. \u00c0\u00c9\u00ce\u00d5\u00dc "
                            "\u00e0\u00e9\u00ee\u00f5\u00fc \u00d1and\u00fa \u0130stanbul "
                            "\u0131i \u00df \u1e9e \u01c5\u01c6\n",
    "combining": "e\u0301 a\u0300\u0301 n\u0303 \u0301alone x\u20d7 Z\u0335\u0321a\u0336l"
                 "\u0337g\u0338o A\u0301B\u0301 \u0301A\n",
    "emoji_symbols": "I \u2764\ufe0f emoji \U0001f44d\U0001f3fd \U0001f468\u200d\U0001f469"
                     "\u200d\U0001f467 \U0001f1e9\U0001f1f0 \u2713 \u2605 \u2192 \u2211"
                     "\u222b\u221a \u20ac\u00a3\u00a5 \u00a9\u00ae\u2122 \u2026\u2014\u2013\n",
    "punctuation": "!!! ??? ... --- ''' \"\"\" ((())) [[]] {{}} <<>> /// \\\\ ||| @@@ ### "
                   "$$$ %%% ^^^ &&& *** ~~~ `` ;; ::\n/path/to/file\r\n//\n!/\n",
    "special": None,  # per model: SPECIAL
    "special_like": None,
    "mixed_scripts": "abc\u0410\u0411\u0412abc \u4e2da\u6587b x\u65e5y 123\u4e2d \u4e2d123 "
                     "a\u0661b\n",
    "control_chars": "a\x01b\x02\x1fc\x7fd\x1ce\x1df\x0bg\x0ch\x00i\n",
    "urls_paths": "https://example.com/a/b?c=d&e=f#g mailto:x@y.z C:\\Windows\\System32 "
                  "~/.config/x.json\n",
    "long_runs": "a" * 3000 + " " + "Ab" * 500 + " " + "1" * 100 + " " * 200 + "x" +
                 "\n" * 50 + "!" * 300,
    "markdown": "# Title\n\n- item **bold** _it_ `code`\n\n```c\nint x = 1;\n```\n"
                "| a | b |\n|---|---|\n",
}

# The texts with special tokens, per model: (special, special_like, a token to insert).
SPECIAL = {
    "inkling": ("<|message_user|><|content_text|>Hi there<|end_message|><|message_model|>\n"
                "<|end_message|> text<|content_thinking|>x",
                "<|not_a_token|> <|end_message <|end_message|",
                "<|end_message|>"),
    "qwen4": ("<|im_start|>user\nHi there<|im_end|>\n<|im_start|>assistant\n<think>\nx\n</think>"
              "\n\n<tool_call>\n{\"a\": 1}\n</tool_call><|im_end|><|endoftext|> text",
              "<|not_a_token|> <|im_end <|im_end| <think <tool_call>>",
              "<|im_end|>"),
    "nemochonk": ("<s>[SYSTEM_PROMPT]Be brief.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": "
                  "\"low\"}[/MODEL_SETTINGS][INST]Hi there[/INST][THINK]x[/THINK]Hello[TOOL_CALLS]"
                  "get_weather[ARGS]{\"city\": \"Copenhagen\"}</s>[TOOL_RESULTS]{\"t\": 3}"
                  "[/TOOL_RESULTS] text<SPECIAL_500><unk><pad>",
                  "[NOT_A_TOKEN] [INST [/INST [THINK]] [[INST]] <s <SPECIAL_ > <SPECIAL_1000>",
                  "[INST]"),
}

# What marks a text that may hold special tokens, which is then tokenized both ways.
MARKERS = {
    "inkling": (b"<|", b"<think>", b"<tool_call>"),
    "qwen4": (b"<|", b"<think>", b"<tool_call>"),
    "nemochonk": (b"[", b"<s>", b"</s>", b"<unk>", b"<pad>", b"<SPECIAL"),
}

# Cases of one flavor only, after the others: what its pre-tokenizer does differently.
EXTRA = {
    "nemochonk": {
        "digit_runs": "1 12 123 1234 12345 123456 1234567 12345678 123456789 1234567890 "
                      "00 0000 00000 9999999 1.234.567 1,234,567 3.14159265 2026-12-18 "
                      "\u0661\u0662\u0663\u0664\u0665 12\u066345 x1234y A12345b "
                      "12\u00b2345 \u2155\u2156\u2157\u2158 9" + "8" * 40 + "\n",
        "contractions_tekken": "it's IT'S we're WE'RE you've I'd DON'T can't y'all "
                               "rock'n'roll 'tis O'Neil McDONALD'S\n",
    },
}

INVALID = (b"ab\xffcd\xc3(\xe2\x82 x\xf0\x9f\x98 \xed\xa0\x80 \xc0\xaf \xf4\x90\x80\x80 "
           b"\x80\x80 end\xc3")


def texts(llama_cpp, flavor):
    special, special_like, token = SPECIAL[flavor]
    hand = dict(HAND, special=special, special_like=special_like)
    rng = random.Random(20261204)
    cases = [(name, text.encode("utf-8")) for name, text in hand.items()]
    cases.append(("invalid_utf8", INVALID))
    lines = [line for text in hand.values() for line in text.splitlines(True)]
    inserts = ["'s", "'LL", " ", "\n\n", "  ", "\u00a0", "\u00e9", "1234", "\u0301", token]
    for i in range(40):
        s = "".join(rng.choice(lines) for _ in range(rng.randint(1, 6)))
        k = rng.randint(0, len(s))
        cases.append((f"mix{i}", (s[:k] + rng.choice(inserts) + s[k:]).encode("utf-8")))
    pool = list("aAzZ09 '\t\n\r.,!?/-_") + ["\u00e9", "\u00c9", "\u00df", "\u4e2d", "\u0301",
                                              "\u00a0", "\u3000", "\u0661", "\U0001f44d",
                                              "\u01c5", "\u02b0", "\u200d", "\ufeff", "\u0130",
                                              "s", "t", "re", "ll", "S", "T"]
    for i in range(30):
        s = "".join(rng.choice(pool) for _ in range(rng.randint(1, 300)))
        cases.append((f"pool{i}", s.encode("utf-8")))
    for i in range(15):
        cases.append((f"bytes{i}", bytes(rng.randint(0, 255) for _ in range(rng.randint(1, 200)))))
    with open(os.path.join(llama_cpp, "docs", "build.md"), "rb") as f:
        cases.append(("llama.cpp docs/build.md", f.read()[:20000]))
    with open(os.path.join(llama_cpp, "src", "llama-vocab.cpp"), "rb") as f:
        cases.append(("llama.cpp src/llama-vocab.cpp", f.read()[:20000]))
    for name, text in EXTRA.get(flavor, {}).items():
        cases.append((name, text.encode("utf-8")))
    return cases


def tokenize(tool, model, text, special):
    with tempfile.NamedTemporaryFile() as f:
        f.write(text)
        f.flush()
        # --no-bos: rf_tokenize adds none (tekken-num3 asks llama.cpp for one; the others not)
        args = [tool, "-m", model, "-f", f.name, "--ids", "--no-escape", "--log-disable",
                "--no-bos"]
        if not special:
            args.append("--no-parse-special")
        out = subprocess.run(args, capture_output=True, check=True).stdout.decode()
    line = out.strip().splitlines()[-1]
    return [int(x) for x in line.strip("[]").split(",") if x.strip()]


def main():
    tool, model = sys.argv[1], sys.argv[2]
    flavor = sys.argv[3] if len(sys.argv) > 3 else "inkling"
    llama_cpp = os.path.dirname(os.path.dirname(os.path.dirname(os.path.realpath(tool))))
    records = []
    for name, text in texts(llama_cpp, flavor):
        has_special = any(m in text for m in MARKERS[flavor])
        for special in (True, False) if has_special else (True,):
            records.append((special, text, tokenize(tool, model, text, special)))
    out = sys.stdout.buffer
    out.write(b"RFTK" + struct.pack("<I", len(records)))
    for special, text, ids in records:
        out.write(struct.pack("<II", 1 if special else 0, len(text)) + text)
        out.write(struct.pack("<I", len(ids)) + struct.pack(f"<{len(ids)}i", *ids))
    print(f"{len(records)} cases, {sum(len(t) for _, t, _ in records)} bytes of text",
          file=sys.stderr)


main()

#!/usr/bin/env python3
"""Write small GGUF files with gguf-py's writer, for tests/test_gguf.c and the fuzz corpus.

    PYTHONPATH=~/code/3rdparty/llama.cpp/gguf-py python3 tools/fixtures/make_gguf_fixtures.py

gguf-py is an implementation independent of ggml's C reader, so the files check rifosh's
reader against a second writer rather than against rifosh's own. Output:

  tests/data/small.gguf        every scalar key type, string and numeric arrays, and four
                               tensors (f32, f16, q8_0, q4_K) whose bytes are known
  fuzz/corpus/gguf/small.gguf  the same file
  fuzz/corpus/gguf/align64.gguf  general.alignment = 64, two tensors
  fuzz/corpus/gguf/no_tensors.gguf  key/value pairs only

The expected values are written into tests/test_gguf.c by hand; change both together.
"""

from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, GGUFWriter

ROOT = Path(__file__).resolve().parents[2]


def tensor_bytes(n: int, seed: int) -> np.ndarray:
    """n bytes, byte i = (seed + 7 * i) mod 251: easy to recompute in C."""
    return ((seed + 7 * np.arange(n)) % 251).astype(np.uint8)


def q_tensor(rows: int, row_bytes: int, seed: int) -> np.ndarray:
    return tensor_bytes(rows * row_bytes, seed).reshape(rows, row_bytes)


def write_small(path: Path) -> None:
    w = GGUFWriter(path, "rftest")
    w.add_uint8("t.u8", 200)
    w.add_int8("t.i8", -5)
    w.add_uint16("t.u16", 60000)
    w.add_int16("t.i16", -30000)
    w.add_uint32("t.u32", 4000000000)
    w.add_int32("t.i32", -7)
    w.add_float32("t.f32", 1.5)
    w.add_uint64("t.u64", 1 << 40)
    w.add_int64("t.i64", -(1 << 40))
    w.add_float64("t.f64", -0.125)
    w.add_bool("t.bool", True)
    w.add_string("t.string", "héllo")
    w.add_array("t.strings", ["a", "", "bcd"])
    w.add_array("t.ints", [1, -2, 3])  # gguf-py writes Python ints as i32
    # f32 [3, 2] and f16 [4]: numpy shapes are reversed (ne[0] last).
    w.add_tensor("a.f32", np.arange(6, dtype=np.float32).reshape(2, 3) - 2.5)
    w.add_tensor("b.f16", np.array([1.0, -2.0, 0.5, 65504.0], dtype=np.float16))
    w.add_tensor("c.q8_0", q_tensor(2, 68, 1), raw_dtype=GGMLQuantizationType.Q8_0)
    w.add_tensor("d.q4_K", q_tensor(3, 144, 2), raw_dtype=GGMLQuantizationType.Q4_K)
    finish(w)


def write_align64(path: Path) -> None:
    w = GGUFWriter(path, "rftest")
    w.data_alignment = 64
    w.add_custom_alignment(64)
    w.add_tensor("x", np.ones(5, dtype=np.float32))
    w.add_tensor("y", np.full(3, 2.0, dtype=np.float32))
    finish(w)


def write_no_tensors(path: Path) -> None:
    w = GGUFWriter(path, "rftest")
    w.add_string("general.name", "empty")
    w.add_uint32("t.u32", 1)
    finish(w)


def finish(w: GGUFWriter) -> None:
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()


def main() -> None:
    data = ROOT / "tests" / "data"
    corpus = ROOT / "fuzz" / "corpus" / "gguf"
    corpus.mkdir(parents=True, exist_ok=True)
    write_small(data / "small.gguf")
    (corpus / "small.gguf").write_bytes((data / "small.gguf").read_bytes())
    write_align64(corpus / "align64.gguf")
    write_no_tensors(corpus / "no_tensors.gguf")
    for p in [data / "small.gguf", *sorted(corpus.iterdir())]:
        print(p.relative_to(ROOT), p.stat().st_size)


if __name__ == "__main__":
    main()

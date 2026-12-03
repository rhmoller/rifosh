#!/usr/bin/env python3
"""Write the Q4_K test fixture: raw blocks and their dequantized values.

    PYTHONPATH=~/code/3rdparty/llama.cpp/gguf-py python3 tools/fixtures/make_q4k_fixture.py MODEL.gguf

The expected values come from gguf-py's numpy dequantizer, written independently of ggml's C
code, so rifosh's dequantizer is checked against a second implementation rather than against
a reading of the first.

Blocks, 64 in all:
  27  real rows from the stock model's ffn_gate_up_exps (3 rows of 9 blocks, from different
      layers, experts and rows, including the very last row of a tensor)
   5  edge cases: all zero, every 6-bit scale and min at 63 with all nibbles 15, negative d,
      subnormal d and dmin, and the largest finite d
  32  random bytes with random finite f16 d and dmin

Output: tests/data/q4k_blocks.bin (64 x 144 bytes) and tests/data/q4k_dequant.rft (f32,
shape 256 x 64, in the format of src/rf_tensor_file.h).
"""

import struct
import sys
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader
from gguf.quants import dequantize

BLOCK_BYTES = 144
BLOCK_WEIGHTS = 256
ROW_BLOCKS = 9  # 2304 weights
OUT = Path(__file__).resolve().parents[2] / "tests" / "data"

# (layer, expert, row) of the real rows to take.
REAL_ROWS = [(0, 0, 0), (0, 127, 2303), (23, 64, 1151)]


def real_blocks(model_path):
    reader = GGUFReader(model_path)
    tensors = {t.name: t for t in reader.tensors}
    out = []
    for layer, expert, row in REAL_ROWS:
        t = tensors[f"blk.{layer}.ffn_gate_up_exps.weight"]
        assert t.tensor_type == GGMLQuantizationType.Q4_K
        k, rows, experts = (int(x) for x in t.shape)
        assert (k, rows, experts) == (2304, 2304, 128)
        raw = np.asarray(t.data).view(np.uint8).reshape(-1)
        row_bytes = ROW_BLOCKS * BLOCK_BYTES
        start = (expert * rows + row) * row_bytes
        out.append(raw[start:start + row_bytes].copy())
    return np.concatenate(out).reshape(-1, BLOCK_BYTES)


def f16_bits(value):
    return np.array([value], dtype=np.float16).view(np.uint16)[0]


def edge_blocks():
    blocks = np.zeros((5, BLOCK_BYTES), dtype=np.uint8)
    # 0: all zero.
    # 1: every scale and min 63, every nibble 15, d = 1, dmin = 0.5.
    blocks[1, 0:2] = np.frombuffer(struct.pack("<H", f16_bits(1.0)), np.uint8)
    blocks[1, 2:4] = np.frombuffer(struct.pack("<H", f16_bits(0.5)), np.uint8)
    blocks[1, 4:16] = 0xFF
    blocks[1, 16:] = 0xFF
    # 2: negative d, mixed scales and nibbles.
    blocks[2, 0:2] = np.frombuffer(struct.pack("<H", f16_bits(-0.0123)), np.uint8)
    blocks[2, 2:4] = np.frombuffer(struct.pack("<H", f16_bits(0.0045)), np.uint8)
    blocks[2, 4:16] = np.arange(12, dtype=np.uint8) * 21
    blocks[2, 16:] = np.arange(128, dtype=np.uint8) * 7
    # 3: subnormal d and dmin.
    blocks[3, 0:2] = np.frombuffer(struct.pack("<H", 0x0001), np.uint8)
    blocks[3, 2:4] = np.frombuffer(struct.pack("<H", 0x03FF), np.uint8)
    blocks[3, 4:16] = 0xA5
    blocks[3, 16:] = 0x5A
    # 4: largest finite d, small dmin.
    blocks[4, 0:2] = np.frombuffer(struct.pack("<H", 0x7BFF), np.uint8)
    blocks[4, 2:4] = np.frombuffer(struct.pack("<H", f16_bits(1e-3)), np.uint8)
    blocks[4, 4:16] = 0x3C
    blocks[4, 16:] = 0x96
    return blocks


def random_blocks(count, seed=0x5144):
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, 256, size=(count, BLOCK_BYTES), dtype=np.uint8)
    for b in blocks:
        for offset in (0, 2):
            while True:  # any finite f16, either sign
                bits = int(rng.integers(0, 1 << 16))
                if (bits & 0x7C00) != 0x7C00:
                    break
            b[offset:offset + 2] = np.frombuffer(struct.pack("<H", bits), np.uint8)
    return blocks


def write_rft(path, name, values):
    count, = values.shape
    ne = (BLOCK_WEIGHTS, count // BLOCK_WEIGHTS)
    header = b"RFT1" + struct.pack("<II", 0, len(ne)) + b"".join(struct.pack("<Q", n) for n in ne)
    header += struct.pack("<I", len(name)) + name.encode()
    path.write_bytes(header + values.astype("<f4").tobytes())


def main(argv):
    if len(argv) != 2:
        raise SystemExit(__doc__)
    blocks = np.concatenate([real_blocks(argv[1]), edge_blocks(), random_blocks(32)])
    assert blocks.shape == (64, BLOCK_BYTES)
    values = dequantize(blocks.reshape(-1), GGMLQuantizationType.Q4_K).astype(np.float32)
    assert values.shape == (64 * BLOCK_WEIGHTS,)
    assert np.all(np.isfinite(values))

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "q4k_blocks.bin").write_bytes(blocks.tobytes())
    write_rft(OUT / "q4k_dequant.rft", "q4k_dequant", values)
    print(f"wrote {len(blocks)} blocks to {OUT}")


if __name__ == "__main__":
    sys.exit(main(sys.argv))

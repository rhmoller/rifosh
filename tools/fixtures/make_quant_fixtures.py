#!/usr/bin/env python3
"""Write the quantization test fixtures: raw blocks and their dequantized values.

    PYTHONPATH=~/code/3rdparty/llama.cpp/gguf-py python3 tools/fixtures/make_quant_fixtures.py MODEL.gguf

MODEL.gguf is the stock Inkling-2-Mini-Q4_K_M.gguf. The expected values come from gguf-py's
numpy dequantizer, written independently of ggml's C code, so rifosh's dequantizer is checked
against a second implementation rather than against a reading of the first.

For each type, tests/data/<type>_blocks.bin holds the raw blocks and <type>_dequant.rft their
values (f32, shape block_weights x blocks, in the format of src/rf_tensor_file.h):

  q4_k  64 blocks: 27 real (three rows of ffn_gate_up_exps from different layers, experts and
        rows, including the last row of a tensor), 5 edge cases, 32 random
  q8_0  128 blocks: 72 real (two rows of blk.0.ffn_down_exps), 4 edge cases, 52 random
  q5_0  128 blocks: 72 real (two rows of blk.6.ffn_down_exps), 4 edge cases, 52 random

Random blocks are random bytes with a random finite f16 in every f16 field. The q4_k output
is byte-identical to what the earlier make_q4k_fixture.py wrote.
"""

import struct
import sys
from pathlib import Path

import numpy as np
from gguf import GGMLQuantizationType, GGUFReader
from gguf.quants import dequantize

OUT = Path(__file__).resolve().parents[2] / "tests" / "data"


def f16(value):
    return np.frombuffer(np.array([value], dtype=np.float16).tobytes(), np.uint8)


def u16(bits):
    return np.frombuffer(struct.pack("<H", bits), np.uint8)


class Format:
    def __init__(self, name, qtype, block_bytes, block_weights, half_offsets):
        self.name = name
        self.qtype = qtype
        self.block_bytes = block_bytes
        self.block_weights = block_weights
        self.half_offsets = half_offsets


Q4_K = Format("q4_k", GGMLQuantizationType.Q4_K, 144, 256, (0, 2))
Q8_0 = Format("q8_0", GGMLQuantizationType.Q8_0, 34, 32, (0,))
Q5_0 = Format("q5_0", GGMLQuantizationType.Q5_0, 22, 32, (0,))


def real_blocks(reader, fmt, tensor_name, rows_wanted, shape):
    """Blocks of the given (layer, expert, row) rows of an expert tensor."""
    tensors = {t.name: t for t in reader.tensors}
    out = []
    for layer, expert, row in rows_wanted:
        t = tensors[tensor_name.format(layer=layer)]
        assert t.tensor_type == fmt.qtype, (t.name, t.tensor_type)
        k, rows, experts = (int(x) for x in t.shape)
        assert (k, rows, experts) == shape
        raw = np.asarray(t.data).view(np.uint8).reshape(-1)
        row_bytes = k // fmt.block_weights * fmt.block_bytes
        start = (expert * rows + row) * row_bytes
        out.append(raw[start:start + row_bytes].copy())
    return np.concatenate(out).reshape(-1, fmt.block_bytes)


def q4_k_edge_blocks():
    blocks = np.zeros((5, 144), dtype=np.uint8)
    # 0: all zero.
    # 1: every scale and min 63, every nibble 15, d = 1, dmin = 0.5.
    blocks[1, 0:2] = f16(1.0)
    blocks[1, 2:4] = f16(0.5)
    blocks[1, 4:] = 0xFF
    # 2: negative d, mixed scales and nibbles.
    blocks[2, 0:2] = f16(-0.0123)
    blocks[2, 2:4] = f16(0.0045)
    blocks[2, 4:16] = np.arange(12, dtype=np.uint8) * 21
    blocks[2, 16:] = np.arange(128, dtype=np.uint8) * 7
    # 3: subnormal d and dmin.
    blocks[3, 0:2] = u16(0x0001)
    blocks[3, 2:4] = u16(0x03FF)
    blocks[3, 4:16] = 0xA5
    blocks[3, 16:] = 0x5A
    # 4: largest finite d, small dmin.
    blocks[4, 0:2] = u16(0x7BFF)
    blocks[4, 2:4] = f16(1e-3)
    blocks[4, 4:16] = 0x3C
    blocks[4, 16:] = 0x96
    return blocks


def q8_0_edge_blocks():
    blocks = np.zeros((4, 34), dtype=np.uint8)
    # 0: all zero.
    # 1: d = 1, quants -128 and 127 alternating.
    blocks[1, 0:2] = f16(1.0)
    blocks[1, 2::2] = 0x80
    blocks[1, 3::2] = 0x7F
    # 2: subnormal d, every quant value from -16 to 15.
    blocks[2, 0:2] = u16(0x0001)
    blocks[2, 2:] = (np.arange(32) - 16).astype(np.int8).view(np.uint8)
    # 3: largest finite negative d, quants -1.
    blocks[3, 0:2] = u16(0xFBFF)
    blocks[3, 2:] = 0xFF
    return blocks


def q5_0_edge_blocks():
    blocks = np.zeros((4, 22), dtype=np.uint8)
    # 0: all zero: every quant is 0 - 16.
    # 1: d = 1, every bit set: every quant is 31 - 16.
    blocks[1, 0:2] = f16(1.0)
    blocks[1, 2:] = 0xFF
    # 2: subnormal d, high bits in only the second half, nibbles counting up.
    blocks[2, 0:2] = u16(0x0001)
    blocks[2, 4:6] = 0xFF
    blocks[2, 6:] = np.arange(16, dtype=np.uint8) * 17
    # 3: largest finite d, alternating high bits.
    blocks[3, 0:2] = u16(0x7BFF)
    blocks[3, 2:6] = 0xAA
    blocks[3, 6:] = 0x5C
    return blocks


def random_blocks(fmt, count, seed):
    rng = np.random.default_rng(seed)
    blocks = rng.integers(0, 256, size=(count, fmt.block_bytes), dtype=np.uint8)
    for b in blocks:
        for offset in fmt.half_offsets:
            while True:  # any finite f16, either sign
                bits = int(rng.integers(0, 1 << 16))
                if (bits & 0x7C00) != 0x7C00:
                    break
            b[offset:offset + 2] = u16(bits)
    return blocks


def write_rft(path, name, values, block_weights):
    count, = values.shape
    ne = (block_weights, count // block_weights)
    header = b"RFT1" + struct.pack("<II", 0, len(ne)) + b"".join(struct.pack("<Q", n) for n in ne)
    header += struct.pack("<I", len(name)) + name.encode()
    path.write_bytes(header + values.astype("<f4").tobytes())


def write_fixture(fmt, blocks):
    values = dequantize(blocks.reshape(-1), fmt.qtype).astype(np.float32)
    assert values.shape == (len(blocks) * fmt.block_weights,)
    assert np.all(np.isfinite(values))
    (OUT / f"{fmt.name}_blocks.bin").write_bytes(blocks.tobytes())
    write_rft(OUT / f"{fmt.name}_dequant.rft", f"{fmt.name}_dequant", values, fmt.block_weights)
    print(f"{fmt.name}: wrote {len(blocks)} blocks")


def main(argv):
    if len(argv) != 2:
        raise SystemExit(__doc__)
    reader = GGUFReader(argv[1])
    OUT.mkdir(parents=True, exist_ok=True)

    gate_up = "blk.{layer}.ffn_gate_up_exps.weight"
    down = "blk.{layer}.ffn_down_exps.weight"
    write_fixture(Q4_K, np.concatenate([
        real_blocks(reader, Q4_K, gate_up, [(0, 0, 0), (0, 127, 2303), (23, 64, 1151)],
                    (2304, 2304, 128)),
        q4_k_edge_blocks(),
        random_blocks(Q4_K, 32, 0x5144),
    ]))
    write_fixture(Q8_0, np.concatenate([
        real_blocks(reader, Q8_0, down, [(0, 0, 0), (0, 127, 2303)], (1152, 2304, 128)),
        q8_0_edge_blocks(),
        random_blocks(Q8_0, 52, 0x5180),
    ]))
    write_fixture(Q5_0, np.concatenate([
        real_blocks(reader, Q5_0, down, [(6, 0, 0), (22, 127, 2303)], (1152, 2304, 128)),
        q5_0_edge_blocks(),
        random_blocks(Q5_0, 52, 0x5150),
    ]))


if __name__ == "__main__":
    sys.exit(main(sys.argv))

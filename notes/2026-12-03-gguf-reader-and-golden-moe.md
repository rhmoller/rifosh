# 2026-12-03 — GGUF reader; expert matmuls checked against llama.cpp

Branch `expert-matvec`. Reader in `src/rf_gguf.{h,c}`; comparisons in
`tests/model/test_golden_moe.c` (CPU) and `tests/model/test_golden_moe_gpu.c` (our kernels).

## GGUF reader

- `rf_gguf_parse` works on any byte image; `rf_gguf_open` maps the file read-only and parses the
  mapping. Tensors, keys and strings point into the image and nothing is copied: opening the
  16.6 GB model costs a parse of its 6 MB header.
- It refuses everything `ggml/src/gguf.cpp` refuses (checked against the source at
  `351214714`):
  - versions other than 2 and 3;
  - empty or duplicate keys, duplicate tensor names, names over 63 bytes;
  - unknown value or tensor types, and arrays of arrays;
  - element counts of `INT64_MAX` or more, and rows that are not whole blocks;
  - a `general.alignment` that is not a u32 power of two;
  - any tensor offset other than the previous tensor's end, rounded up to the alignment.
- It is stricter in three ways: every tensor must lie inside the file (llama.cpp checks this
  later, in its loader), a bool must be 0 or 1, and a tensor name must not contain a NUL byte.
- Counts are checked against the bytes left before anything is allocated, so a header claiming
  2^64 tensors fails at once.
- `rf_quant` now knows the block size, byte size and name of every ggml type (0–43, with
  removed numbers left empty). Dequantization is still only Q4_K, Q8_0 and Q5_0
  (`rf_qtype_supported`).

### Tests

- `tests/test_gguf.c`:
  - an in-memory writer builds well-formed and malformed files;
  - every strict prefix of a valid file is refused, parsed from an exactly sized heap copy so
    ASan sees any overread;
  - 25 malformed files, each refused with a message naming the problem;
  - `tests/data/small.gguf`, written by gguf-py (`tools/fixtures/make_gguf_fixtures.py`): every
    scalar type, string and i32 arrays, and f32, f16, q8_0 and q4_K tensors with known bytes.
- `fuzz/fuzz_gguf.c` checks the parser's contract on whatever it accepts.
  - The first 2-minute run found a bug in the **fuzz target**, not the parser. A tensor with zero
    rows may have an `ne[0]` too large for a row size, and gguf.cpp accepts that. The input is
    now a seed (`fuzz/corpus/gguf/zero-rows-huge-ne0`).
  - Then 92 million runs in 5 minutes found nothing.
- `tests/model/test_model_file.c` (needs `RIFOSH_MODEL`) checks the real model:
  - 704 tensors, architecture `inkling2_loop`, and the hyperparameters rifosh assumes (SITU betas
    4 and 25, loop 6–18 × 3, `loop.varying` false);
  - every expert tensor's type and shape;
  - the seven real rows in the quant fixtures, which gguf-py took from the file, are
    byte-identical at the reader's offsets.
- **Mutation check:** 11 planted bugs, each caught:
  - offsets not checked; i8 not sign-extended; duplicate tensor names allowed; no alignment
    padding;
  - Q8_0 input scale not rounded to f16; Q8_0 and Q8_K quants rounding ties away from zero;
    one input block left unrounded;
  - loop slots mapped to the wrong layer; the SITU linear beta 24 instead of 25;
  - f16 conversion rounding ties away from zero.

## Golden dump changes

- `rf_golden_dump` writes the input of every matrix product it dumps, as `<name>.src1`.
  The MoE input (the normed residual) is an unnamed node, so it could not be selected by name.
- `index.tsv` has an 8th column with each op's source tensors. `test_golden.c` still reads
  7-column dumps.
- The default filter adds `ffn_moe_gate_up` and `ffn_moe_down`. A 3-step dump is now 2718 files
  (was 1999), 103 MB.
- **The old dump was partly computed on the GPU.**
  - The regenerated dump differed from the old one in 1895 of 1998 shared tensors. The
    difference starts at 1e-7 in layer 0 of the prompt step and grows to a few 1e-3 relative by
    layer 4. It also flips two expert choices in visit 2.
  - With op offload on (llama.cpp's default), the scheduler gives ROCm0 work even at `-ngl 0`.
    The scheduler debug log shows ROCm splits in every layer.
  - The dump tool now sets `op_offload = false` whenever no layers are offloaded.
  - Two runs of the new tool are bit-identical, so the dump is now reproducible.
  - The old dump is kept at `~/models/inkling2/golden/q4km-cpu-france-v1`.
- **Correction: the golden run does not repack Q4_K.** The down projection entry said it did.
  - The load log says `ROCm_Host model buffer size = 16656.99 MiB`: every weight sits in ROCm's
    pinned host buffer.
  - `make_cpu_buft_list` (llama-model.cpp) lists a GPU's host buffer type before the CPU's
    extra (repack) types, and a ROCm device is present even at `-ngl 0`.
  - So Q4_K takes the plain `ggml_vec_dot_q4_K_q8_K` path. Its input is Q8_K as on the repack
    path, so the comparison is unaffected.
  - A llama.cpp built without HIP would repack. Its sums would come out in a different order,
    but the inputs would be quantized the same way.

## Result: the formats are read exactly

All 3 steps × 48 visits × every token × 8 experts × every row: 6,193,152 rows per product.
The error is |ours − golden| / Σ|w·x| of the row.

| Product | Input | Max error / Σ\|w·x\| | RMS error / RMS |
|---|---|---|---|
| gate_up, CPU reference (double) | rounded as llama.cpp | 1.3e-7 | 1.9e-7 |
| gate_up, our Q4_K kernel | rounded as llama.cpp | 1.1e-7 | 2.8e-7 |
| down, CPU reference (double) | rounded as llama.cpp | 2.8e-7 | 1.1e-7 |
| down, our Q8_0/Q5_0 kernels | rounded as llama.cpp | 4.9e-7 | 1.5e-7 |
| gate_up, either | f32 | 3.8e-3 | **6.3e-3** |
| down, either | f32 | 2.0e-2 | **1.0e-2** |

- **Rounded the way llama.cpp rounds it, the input gives llama.cpp's output to float rounding**,
  on the CPU and on the GPU kernels alike. Our readings of Q4_K, Q8_0 and Q5_0, of Q8_K and of
  x86's Q8_0 quantization are exact. The test tolerance is 1e-5.
  - Ties do occur in real inputs. Rounding them away from zero is caught by the golden test as
    well as the unit test.
- **SITU matches bit for bit**: `ffn_moe_situ` recomputed from `ffn_moe_gate_up` as
  `4 tanh(g/4) · sigmoid(g) · 25 tanh(u/25)` has error 0.
- **The f32 input is far from llama.cpp's output: 0.6% RMS for gate_up, 1% for down.** My
  estimate in the down projection entry (1e-4 to 1e-3 of Σ|w·x|) was low by about 10×.
  - The worst rows are all in step 0, token 0 (the BOS token), visit slot 41. (Guess: the first
    token's activations have outliers, and one large input crushes the 8-bit steps of the rest
    of its block.)
  - The difference is llama.cpp's quantization error, not ours: f32 is the exact input.

## What this means

"Same tokens as llama.cpp" is now in question. Each expert matmul differs from llama.cpp by
about 1% when we keep the input in f32. The difference passes through 48 visits and every
other quantized matmul in the model.

- Option A: keep f32 and measure what reaches the logits. Some divergence from llama.cpp's
  tokens would be accepted, because we would be the more accurate one.
- Option B: quantize the input the way llama.cpp's CPU backend does (Q8_K / Q8_0) and match it
  tightly. Decode is bandwidth-bound, so this costs little speed: a quantization pass per input
  (2304 or 8 × 1152 floats), or work inside the fused kernel.
- llama.cpp's HIP backend quantizes to Q8_1, so llama.cpp on this GPU does not match llama.cpp
  on the CPU either. Which of the two is "llama.cpp's output"?

I have not decided; it needs the whole model running to see the effect on logits and tokens.
The comparison infrastructure supports both: `rf_ggml_round_input` is the emulation.

*Since:* decided for f32. Over 1714 steps it changes no token where llama.cpp's choice is
clear, and the rounding brings no measurable fidelity
([long golden dumps](2026-12-04-long-golden.md#free-running-and-the-f32-question)).

## Speed

Nothing changed in the kernels. The GPU golden test takes 41 s under ASan. Most of that is the
CPU computing Σ|w·x| for the tolerance; the uploads are one layer at a time, 740 MB each.

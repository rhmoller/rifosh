# 2026-12-03 — Q8_0 and Q5_0 expert matvec (down projection, decode)

Branch `expert-matvec`. Kernels in `src/kernels/moe_legacy.hip`, launchers
`rf_moe_matvec_q8_0` and `rf_moe_matvec_q5_0` in `src/rf_kernels.h`.

## The job

Per layer visit, `blk.N.ffn_down_exps.weight` (128 experts × 2304 rows × 1152) times each
selected expert's own 1152-wide input (silu(gate) · up), for 8 experts: 8 × 2304 outputs.
The stock file mixes two formats:

| Layers | Format | Bytes per expert | Visits per token |
|---|---|---|---|
| 0–5, 8, 11, 14, 17, 20, 23 | Q8_0 (34-byte blocks of 32) | 2,820,096 | 20 |
| 6, 7, 9, 10, 12, 13, 15, 16, 18, 19, 21, 22 | Q5_0 (22-byte blocks of 32) | 1,824,768 | 28 |

That is 430.3 + 389.8 = 820.1 MiB per token, matching LEARNINGS.md 3. Read from the GGUF
with gguf-py; the pattern is "Q8_0 on the prelude and every third layer from 8".

## Layout

Both blocks are only 2-byte aligned, so the Q4_K kernel's 16-byte loads do not carry over.
A *pair* of blocks is a whole number of words (68 and 44 bytes), so the unit of work is a pair
of 64 weights: block B's fields are word-aligned, block A's sit 2 bytes off and come back with
one funnel shift (`v_alignbit`) per word.

An expert's rows are contiguous, so a tile of 16 rows is one contiguous run of 288 pairs.
Thread t takes pairs t, t+256, …; neighbouring lanes read neighbouring pairs, the bandwidth
probe's streaming pattern. Partial sums go to LDS and one thread per row adds its 18 partials
in order, so results are deterministic.

## Correctness

- `rf_quant.{h,c}` replaces `rf_q4k`: one dequantizer and one double-precision reference
  matvec for Q4_K, Q8_0 and Q5_0, keyed by ggml's type numbers (6, 8, 12) so the GGUF reader
  can use them directly. Unknown types are refused.
- Fixtures from gguf-py (`tools/fixtures/make_quant_fixtures.py`): 128 blocks each of Q8_0 and
  Q5_0. Two real rows from layers 0 and 6/22, edge blocks (-128/127 quants, every fifth bit
  set or clear, subnormal and largest d) and random blocks. The regenerated Q4_K fixture is
  byte-identical to the old one.
- `tests/gpu/test_moe_matvec.c` runs every format through:
  - the model's shape;
  - 37 rows with repeated experts, with per-expert and with shared inputs;
  - run-time row lengths (64 and 320 for the pair kernels);
  - a partial last tile (300 rows);
  - a row too long for 16 rows of partials in LDS (k = 128000, which shrinks the tile to 8);
  - the fixture blocks;
  - argument rejection.
- **Mutation check**: 10 planted bugs, each caught by its own format's test and by no other:
  - block B's scale from the wrong half-word;
  - block A not realigned;
  - block B using block A's inputs;
  - unsigned Q8_0 quants;
  - Q5_0 fifth bits from bit 12;
  - Q5_0 offset 15;
  - Q5_0 block A's high bits not realigned;
  - pair index fixed at 18;
  - the reduction skipping a pair;
  - no barrier before the reduction.
- The test rewrite turned up a bug in the old Q4_K reference test: its inputs
  `(i * 37 % 101) - 50` were computed in `size_t`, so half of them wrapped to about 3.7e17.
  It passed because the check is relative. Fixed.

## Speed

`build/release/bench/bench_moe --tokens 100`, release preset, ROCm clang: per token, 48
launches, 8 random distinct experts each, per-expert inputs.

| | MiB/token | µs/token | GB/s | Kernel alone (rocprofv3) |
|---|---|---|---|---|
| Down, all visits | 820.1 | 4166 | 206.4 | |
| Q8_0 visits only | 430.3 | 2086 | 216.3 | 97.5 µs, **231.5 GB/s** (ideal 94.0 µs) |
| Q5_0 visits only | 389.8 | 2072 | 197.3 | 66.2 µs, **220.6 GB/s** (ideal 60.8 µs) |

Rows per workgroup made little difference (GB/s, all visits, means of 1 to 6 runs):

| 8 | 16 | 24 | 32 | 64 | 128 | 256 |
|---|---|---|---|---|---|---|
| 203.5 | **205.1** | 203.0 | 204.1 | 202.6 | 200.1 | 201.6 |

16 rows beat 64 in each of three alternating runs, by 2.6 to 4.3 GB/s. 90 VGPRs, no scratch,
16 waves per SIMD: registers are not the limit this time.

- **The first layout was already near the ceiling.** Streaming contiguous pairs with an LDS
  reduction works for formats whose blocks do not align, and it does not depend on k fitting
  a wave.
- **Launch gaps now cost more than the kernels lose.** The gap between consecutive kernels is
  6.8 µs (the same as for Q4_K), 48 × 6.8 = 325 µs per token: 8% of the down projection. Q5_0
  suffers most because its kernels are shortest (66 µs).
- **Q5_0 decodes at 92% of the ceiling, Q8_0 at 96%.** Q5_0 spends more ALU per byte: fifth-bit
  extraction for every weight. (Guess, not profiled at instruction level.)

The gate+up figure in the combined benchmark is 211 GB/s, against 215 in the old
`bench_moe_q4k`. The bandwidth probe also read 2% lower in the same session (237 against
242 GB/s), so I take it to be the machine's state, not a regression.

## Open questions

- ~~Activation quantization in llama.cpp~~ **Answered below** (checked in the source the same
  day).
- ~~Launch gaps: what in the 6.8 µs is dispatch and what is the end-of-kernel cache flush?
  Would a HIP graph of one visit's kernels close it?~~ It depends on the previous kernel's
  duration alone, not its writes, LDS or grid: [2026-12-04-batch-segments.md](2026-12-04-batch-segments.md#launch-gaps-what-the-68-µs-is).

## Answered: how llama.cpp's CPU backend treats the input vector

Read in `~/code/3rdparty/llama.cpp` at `351214714`, the commit the golden dumps come from.
llama.cpp quantizes the input vector to 8 bits before every quantized dot product; our
kernels keep it in f32.

- **Which format.** `type_traits_cpu[type].vec_dot_type` in `ggml-cpu/ggml-cpu.c` names the
  format the input is converted to. It is Q8_K for Q4_K, and Q8_0 for both Q8_0 and Q5_0.
  `ggml_compute_forward_mul_mat_id`, the MoE path, converts the whole input with that type's
  `from_float` before any dot product.
- **The golden run takes the repack path for Q4_K.** *Wrong; corrected in the
  [GGUF reader entry](2026-12-03-gguf-reader-and-golden-moe.md): with a ROCm device present
  the weights go to the ROCm host buffer and are not repacked. The input is Q8_K either way.*
  - `llama_model_default_params` sets `use_extra_bufts = true`, and on AVX2 Q4_K expert
    tensors are repacked to `q4_K_8x8_q8_K`, which also covers `MUL_MAT_ID`. The input is
    still Q8_K.
  - On x86, Q8_0 and Q5_0 have no repacked layout, so they take the plain path with Q8_0
    inputs.
- **Q8_K** (`quantize_row_q8_K_ref`, which x86 calls directly, and `quantize_mat_q8_K_4x8`,
  which does the same):
  - one f32 scale per 256 inputs;
  - `iscale = -127 / max`, where `max` is the element of largest magnitude with its sign;
  - `q = min(127, nearest_int(iscale * x))`, with ties rounding to even;
  - the scale `d = 1 / iscale` can be negative.
- **Q8_0** (`quantize_row_q8_0` in `arch/x86/quants.c`, AVX):
  - one f16 scale per 32 inputs: `d = amax / 127`, stored as f16;
  - the quants use `127 / amax` in f32, rounded half-to-even (`_mm256_round_ps`, nearest).
  - The dot product then multiplies by the f16-rounded `d`, so scale and quants disagree by
    up to one f16 rounding.
  - The C reference `quantize_row_q8_0_ref` differs: it uses `roundf`, which rounds half away
    from zero, and `1 / d`. A faithful emulation must follow the AVX code, not the reference.
- **Size of the difference (estimate, not measured; measured since, and about 10× larger:
  see the [GGUF reader entry](2026-12-03-gguf-reader-and-golden-moe.md)).** Each input is off by at most half a
  step, `amax / 254` of its block. Over a row of 1152–2304 terms the errors mostly cancel,
  leaving perhaps 1e-4 to 1e-3 of Σ|w·x|. That is far above our kernels' 1e-5 tolerance
  against the f32 reference.

What this means for the golden comparison:

1. **Check our dequantization against llama.cpp tightly.** A CPU reference that quantizes x
   exactly as above (Q8_K for Q4_K, AVX-style Q8_0 for Q8_0/Q5_0) should reproduce
   `ffn_moe_gate_up` and `ffn_moe_down` to float rounding. If it does not, our reading of the
   formats is wrong.
2. **Measure the f32 kernels' difference.** Compare them with the golden values at a looser
   tolerance and record how large the difference is.
3. **Keep the kernels in f32 unless the numbers say otherwise.**
   - Decode is bandwidth-bound, so an 8-bit input buys no speed.
   - Quantizing x costs a pass, or work in a fused kernel.
   - f32 is the more accurate of the two.
   - llama.cpp's HIP backend quantizes too (to Q8_1 in `mmvq`), so no llama.cpp path keeps x
     in f32. "Matching llama.cpp" therefore means the same tokens and close logits, not
     identical bits.

## Next

- Fuse the down projection's neighbours: the router-weighted sum of the 8 expert outputs (now a
  separate step, 8 × 2304 floats written and read back) and silu(gate) · up on its input.
  That removes launches as well as traffic.
- The GGUF reader, then compare gate+up and down with a full golden dump.

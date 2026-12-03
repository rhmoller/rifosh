# Progress

Last updated 2026-12-03 (branch `expert-matvec`).

## Goal

Single-stream decode of Inkling 2 Mini on gfx1151 with llama.cpp's output and as many tokens
per second as the memory bus allows. Decode reads every needed weight once per token, so the
measure of a kernel is its effective read bandwidth against the ~240 GB/s ceiling
(LEARNINGS.md 3.1).

## Decode budget, stock Q4_K_M

Bytes from LEARNINGS.md 3; "ideal" is those bytes at 240 GB/s. 70 tok/s is the ceiling
if everything ran at 240 GB/s with no gaps.

| Part | MiB / token | Ideal ms | Measured ms | GB/s | Status |
|---|---|---|---|---|---|
| Experts, gate+up (Q4_K) | 1094 | 4.78 | 5.42 | 211 | kernel done, [entry](2026-12-03-q4k-expert-matvec.md) |
| Experts, down (Q8_0 / Q5_0) | 820 | 3.58 | 4.17 | 206 | kernels done, [entry](2026-12-03-down-projection.md) |
| Attention and small tensors | 715 | 3.12 | | | |
| Output projection | 362 | 1.58 | | | |
| Loop controllers (F32) | 217 | 0.95 | | | |
| Router | 54 | 0.24 | | | |
| **Total** | **3262** | **14.25** | | | |

Measured times come from benchmarks in `bench/`, include launch gaps, and are recorded in
`bench/baseline.json`.

## Done

- Build, sanitizers, static analysis, fuzzing, coverage and the gate (`tools/check.sh`).
  [Entry](2026-12-03-scaffold-and-baselines.md).
- GPU read bandwidth measured: ~240 GB/s on every kind of memory.
- Golden dumps from llama.cpp's CPU backend, and a model-tier test that checks their structure.
- Q4_K MoE matvec kernel for decode (gate+up), 211–215 GB/s on the decode shape.
- `rf_quant`: CPU dequantizers and reference matvec for Q4_K, Q8_0 and Q5_0, checked against
  gguf-py.
- Q8_0 and Q5_0 MoE matvec kernels (down), 206 GB/s over a token's 48 visits; the kernels
  alone run at 231.5 and 220.6 GB/s.

## Next

1. GGUF reader, then compare the expert outputs with a full golden dump (`--filter .`):
   tightly against a CPU reference that quantizes the input as llama.cpp does, and loosely
   against our f32 kernels, recording the difference. How llama.cpp quantizes the input is
   in the [down projection entry](2026-12-03-down-projection.md#answered-how-llamacpps-cpu-backend-treats-the-input-vector).
2. Fuse around the down projection: silu(gate) · up on its input, the router-weighted sum
   of the 8 expert outputs on its output.
3. The remaining decode parts in budget order: attention, output projection, controllers.
4. Launch gaps (~6.8 µs between kernels) cost 5% of gate+up and 8% of down; HIP graphs or
   fewer, longer launches once a whole layer visit exists.

## Open questions

- Does a read-only *file* mapping registered with `hipHostRegister` read at 240 GB/s like an
  anonymous one? That decides whether the model is mapped or copied.
- The kernels alone reach 220–232 GB/s (92–96% of the ceiling); launch gaps lose more than
  that. Is anything left in the kernels worth chasing before the gaps?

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
| Experts, gate+up (Q4_K) | 1094 | 4.78 | 5.33 | 215 | kernel done, [entry](2026-12-03-q4k-expert-matvec.md) |
| Experts, down (Q8_0 / Q5_0) | 820 | 3.58 | | | next |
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
- Q4_K: CPU dequantizer and reference matvec, checked against gguf-py.
- Q4_K MoE matvec kernel for decode, 215 GB/s on the decode shape.

## Next

1. Down-projection kernels: Q8_0 (12 layers) and Q5_0 (12 layers), with a benchmark each.
2. GGUF reader, then compare the expert outputs with a full golden dump (`--filter .`).
3. The remaining decode parts in budget order: attention, output projection, controllers.
4. Launch gaps (~6.7 µs between kernels) cost about 5% of gate+up; HIP graphs or fewer,
   longer launches once a whole layer visit exists.

## Open questions

- Does a read-only *file* mapping registered with `hipHostRegister` read at 240 GB/s like an
  anonymous one? That decides whether the model is mapped or copied.
- Is the remaining ~6% between the kernel's 226 GB/s and the ceiling worth chasing before
  the launch gaps (5%)?

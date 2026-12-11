# Phase 3: the host building blocks (2026-12-11)

The [architecture review](2026-12-11-architecture-review.md)'s phase 3: what Inkling's pass,
its drafter and Qwen4's pass each wrote for themselves, once. Branch `phase2-ports-2`, after
phase 2's second round. No kernel changed: no `.hip` file is in the diff.

## 1. What is shared now

| Block | What it is | Who took it |
|---|---|---|
| `rf_carver.h` | one device allocation for many buffers, counted then carved | Qwen4's state and scratch (it was Qwen4's), Inkling's pass (17 `hipMalloc`s to 1, the arena apart), the DSpark drafter (21 to 1) |
| `rf_linear.[ch]` | y = W x for Q4_K and Q6_K: the matvec kernels a tile of 8 at a time, or the GEMMs of f16 inputs | Inkling's `matvec` and `gemm`, Qwen4's `product_tile` and `gemm16` |
| `rf_hip_latch` (`rf_gpu`) | a launch's error latched into a pass's `ok`, with what failed | Inkling's `launch`, Qwen4's `LAUNCH` (`rf_qwen4_launch` is gone), the drafter's `LAUNCH` |
| `rf_dequantize_row` (`rf_quant`) | row r of a quantized table as floats | Inkling's and the drafter's embeddings, Qwen4's `gather`, DFlash2's walk |
| `rf_loader_device_copy` | a host block to the device, the loader failed if not | Inkling's loop controllers as BF16, Qwen4's routers as BF16 |

`rf_linear` keeps every bit: the one-token launchers Qwen4 called were the many-token ones with
1 (`rf_matvec_q6_k` called `rf_matvec_q6_k_tokens`, `rf_matvec_q4_k_segments` the
`_tokens` one), so both models' choices were the same kernels. With no caller left in `src/`,
the two one-token wrappers are gone (`tools/exports.py` refused them); tests and
`bench_qwen4` call the `_tokens` form with 1. `rf_dequantize` is now used in `src/` only
through `rf_dequantize_row`: it is in `KEPT`, as the block codec the GPU tests take as their
CPU reference. `test_linear` checks the
tiling (11 tokens, two launches, inputs further apart than k) against the kernels called by
hand, bit for bit, and that F32 is refused. A model's other types keep its own kernels: Qwen4's
BF16 and F32 products are `rf_qwen4_ops.h`'s, which code of no model cannot include.

## 2. Checked

- Release build, 2026-12-11. `ctest -L "gpu|model|slow"` with the gate's model paths (both
  models, both drafters, DFlash2, the golden dumps): 37 of 37 passed, 421 s. Among them both
  models' golden tests, `test_qwen4_spec` (also as the MTP and DFlash2 drafters' suites), the
  family suites and `test_forward_long`.
- `tools/check.sh` (commit): passes on the last state, 441 s (release 37 tests, asan 20,
  msan 32, tsan 32, fuzz 37). It failed three times first: `tools/exports.py` (the two
  wrappers and `rf_dequantize`, above), clang-tidy (includes of `rf_linear.c`, a bound and a
  float `memcmp` in the new tests), and the system compiler's scratch list, which did not name
  phase 2's `segments_q4_k<8, T>`: they spill as their `<9, T>` siblings do, and the list has
  them now (a commit of its own).
- `tools/kernel_code.sh` against phase 2's first round: 275 kernels, the 267 of then with the
  same hashes, and the 8 `segments_q4_k<8, T>` of phase 2's second round. Deleting the two
  wrappers from `.hip` files changed no kernel.

## 3. Left out, and why

- **Qwen4's scratch grown on demand** (the review: ~1.7 GiB less for a decode-only session). A
  session that never prefills more than 8 tokens is one that serves nothing: the server's first
  prompt grows it. And a part of the scratch lives from one pass to the next (the drafters'
  rows, the logits), so the block would have to be split first. Not worth it for no session
  that is used.
- **Inkling's dead visit outputs in the arena** (`visit_kept`): the arena is 4 GiB at 2048
  tokens and only when a prefill comes; reusing within it changes the pass's order of
  writes. **Not tried.**
- **One trace helper**: the two models' trace callbacks have other arguments (a slot; a layer
  and an nth), so what is common is three lines. Left.
- **Feature capture**: one `hipMemcpy2DAsync` each; a function around it would only rename it.
- **Qwen4 on Inkling's projection batch** (`struct projections`: same-input Q4_K products in one
  launch, the input converted to f16 once): a speed change, and no benchmark times a Qwen4
  prefill (`bench_forward` is Inkling's until phase 4 ports it). **Not tried.**
- **The two-pass GGUF loading skeleton** of five models (review 1.3, item 6): not in phase 3's
  list; it goes with phase 4's runtime shapes.

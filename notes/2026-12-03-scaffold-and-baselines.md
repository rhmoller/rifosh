# 2026-12-03 — Scaffold, bandwidth ceiling, golden dumps

Commit `c7c7bb6` on `main`. Written after the fact from the session's record.

## What was built

- C23 host code, HIP (C++20) kernels for gfx1151 with `extern "C"` launchers.
- CMake presets: `asan` (ASan + LSan + UBSan, GPU code included), `msan`, `tsan`, `release`
  (ROCm clang), `gcc` (`-fanalyzer`), `tidy` (clang-tidy on C and on HIP), `coverage`, `fuzz`.
  Warnings are errors everywhere. `tests/canary.c` proves each sanitizer still fires.
- Test tiers: unit, gpu (skipped with exit 77 without a GPU), model (needs a golden dump),
  benchmarks (`tools/bench.sh` against `bench/baseline.json`, 5% tolerance).
- `tools/check.sh` runs the whole gate.

## Toolchain findings

Each cost time to find; README.md's toolchain notes keep the short version.

- **ROCm clang 22 + ASan + UBSan gives a false `odr-violation`** on string-literal globals,
  aborting every test. The sanitizer, tidy and coverage presets compile HIP with the system
  clang (23) against the same ROCm instead; CMake refuses a sanitizer build with ROCm clang.
- **CMake deduplicates a repeated bare `-Xarch_host`**, which pairs the remaining flags
  wrongly. Pass each as `"SHELL:-Xarch_host <flag>"`.
- **No device-side ASan on gfx1151**: it has no xnack. Kernels are checked only by GPU tests
  against CPU references and by golden comparisons.
- **The HSA runtime never frees its per-process state**, so LeakSanitizer needs a
  suppression for `libhsa-runtime64.so`. LSan cannot see GPU memory at all.
- **ThreadSanitizer crashes on glibc's `thrd_create`**; use pthreads.
- **MSan and TSan builds carry no GPU code**: the ROCm runtime is not instrumented.

## Bandwidth ceiling

`bench_bandwidth`, release preset: about 240 GB/s reads on `hipMalloc`, host memory
(coherent or not), managed memory and registered anonymous `mmap`, all alike. The best
grid was 15 blocks of 256 threads, so few long-running blocks win; 80+ blocks lose about
12%. Details in LEARNINGS.md 3.1.

That puts the decode ceiling near 70 tok/s for the stock Q4_K_M and 83 tok/s for A4-H4-E4i.
I first wrote 74 and 87; those were arithmetic slips, corrected before the commit.

## Golden dumps

`tools/golden.sh` builds a dump tool against llama.cpp (commit `35121471409d`) and runs the
CPU backend, writing each named intermediate as an RFT1 tensor file. A dump of "The capital
of France is" confirms the visit order, widths, router behaviour and soft cap of
LEARNINGS.md section 2 (see LEARNINGS.md 3.2). `llama-eval-callback` has no `--no-warmup`.

## Next

The first kernel: the Q4_K expert matvec for gate+up, the largest single item in the decode
budget. See [2026-12-03-q4k-expert-matvec.md](2026-12-03-q4k-expert-matvec.md).

# rifosh

A from-scratch inference engine for Inkling 2 Mini on a Strix Halo box (Radeon 8060S, gfx1151):
host code in C23, GPU kernels in HIP. What is known about the model and the machine is in
[LEARNINGS.md](LEARNINGS.md); where the work stands is in [notes/progress.md](notes/progress.md).

## Running

The model runs from text (tokenized as llama.cpp tokenizes it) or token ids, greedy, printing
text and timing:

```sh
cmake --workflow --preset release
build/release/src/rifosh generate path/to/Inkling-2-Mini-Q4_K_M.gguf -p "The capital of France is" -n 40
build/release/src/rifosh generate path/to/Inkling-2-Mini-Q4_K_M.gguf 371,151451,149879,151194,149884 -n 40
```

`-f FILE` reads the prompt from a file. Special tokens written in it are parsed, so a chat
turn is `<|message_user|><|content_text|>...<|end_message|><|message_model|><|content_text|>`.

`--llama-rounding` rounds every matmul input as llama.cpp's CPU backend does, for comparing
with its golden dumps; `--context N` sets the KV cache length (default 4096).

## Requirements

CMake 3.28+, Ninja, clang (with compiler-rt, clang-tidy, clang-format, llvm-cov), gcc, cppcheck,
python3, jq, and ROCm in `/opt/rocm`. For golden dumps, a llama.cpp tree with Inkling 2 support
built with HIP (default `~/code/3rdparty/llama.cpp/build-hip`).

## Layout

| Path | What |
|---|---|
| `src/` | The engine. Host C23; kernels go in `.hip` files with small `extern "C"` launchers. |
| `tests/` | Unit tests (`rf_test.h` harness); `tests/gpu/` GPU tests; `tests/model/` model tests. |
| `fuzz/` | libFuzzer targets for everything that parses bytes, with seed corpora. |
| `bench/` | Benchmarks, compared against `bench/baseline.json`. |
| `tools/` | The gate (`check.sh`), fuzzing, coverage, benchmarks, and the golden-dump tool. |
| `notes/` | The notebook: findings and progress, one dated entry per piece of work. |

## Building and testing

Each preset is a build flavour in `build/<preset>/`. A workflow configures, builds and runs the
tests:

```sh
cmake --workflow --preset asan
```

| Preset | Compiler | GPU code | What it checks |
|---|---|---|---|
| `asan` | clang | yes | AddressSanitizer, LeakSanitizer and UBSan on host code. The everyday build. |
| `msan` | clang | no | MemorySanitizer: reads of uninitialised memory. |
| `tsan` | clang | no | ThreadSanitizer: data races. |
| `release` | ROCm clang | yes | The tests against optimised code; the benchmarks run from here. |
| `gcc` | gcc + ROCm clang | yes | A second compiler's warnings plus `-fanalyzer` on C, optimised. |
| `tidy` | clang | yes | clang-tidy (with the Clang Static Analyzer) on C and on HIP. |
| `coverage` | clang | yes | llvm-cov instrumentation of host C; use `tools/coverage.sh`. |
| `fuzz` | clang | no | libFuzzer with AddressSanitizer and UBSan; use `tools/fuzz.sh`. |

"clang" is the system clang (23); "ROCm clang" is AMD's clang 22 in `/opt/rocm/lib/llvm`, the
compiler llama.cpp's HIP build uses. Kernels are therefore built and tested by both.

Warnings are errors in every preset, and any sanitizer report fails the test that produced it.
The Debug presets (`asan`, `tidy`, `coverage`) leave host code unoptimised but build kernels at
`-O3`, as release does: there is no device-side sanitizer to help, and -O0 kernels made the model
tests ~50× slower.

Other targets, available in any configured preset:

```sh
cmake --build --preset asan --target format         # clang-format, in place
cmake --build --preset asan --target format-check
cmake --build --preset asan --target cppcheck       # C only
```

## Test tiers

| Tier | Label | Runs in | Needs |
|---|---|---|---|
| Unit | none | every preset | nothing |
| GPU | `gpu` | presets with GPU code | a visible GPU, else "Not Run" |
| Model | `model` | every preset | `RIFOSH_GOLDEN_DIR` (a golden dump), and for the whole-model tests `RIFOSH_MODEL` (the GGUF) and `RIFOSH_GOLDEN_LONG_DIR` (the long dumps), else "Not Run" |
| Benchmarks | none (not CTest) | `tools/bench.sh` | the GPU, a quiet machine |

Select by label with CTest, e.g. `ctest --preset asan -L gpu` or `-LE model`. The few tests that
take most of the suite's time also carry the label `slow`; `-LE slow` leaves them out while
iterating. CTest runs 8 tests at a time; GPU tests hold the resource lock `gpu`, so they run one
at a time, alongside CPU tests.

## The gate

```sh
tools/check.sh [quick|commit|full] [--changed] [--keep-going] [--snapshot]
```

runs the checks cheapest first, stops at the first failure, and ends with a pass/fail line and
the time of each step.

| Tier | What | When |
|---|---|---|
| `quick` | format check, cppcheck, the release build, its tests without `slow` | while iterating |
| `commit` | format check, cppcheck, every preset built (so gcc `-fanalyzer` and clang-tidy too), then the tests of release, asan, msan and tsan and the fuzz corpus replay | before each commit |
| `full` (default) | `commit`, plus gcc's tests, each fuzz target for 10 seconds (`RIFOSH_FUZZ_SECONDS`), the coverage report and the benchmark comparison (`RIFOSH_SKIP_BENCH=1` leaves it out) | before merging, and for milestones |

The `tidy` preset is built but its tests are not run: they would repeat asan's without the
sanitizers.

- `--changed` runs only the tests whose inputs changed since they last passed in that preset:
  the test executable, which Ninja relinks when anything compiled into it changes, and the
  sources or corpus named on its command line (`tools/changed_tests.py`). A documentation-only
  change runs no tests; a kernel change runs no msan or tsan tests, as those builds have no GPU
  code. It does not track the environment (`RIFOSH_MODEL` and the like) or `tests/data`. After
  changing those, run without it.
- `--keep-going` runs every step after a failure.
- `--snapshot` runs the gate in a second worktree (`../rifosh-gate`, or `RIFOSH_GATE_TREE`)
  holding the current tree, uncommitted and untracked files included. You can go on editing
  while it runs. The worktree keeps its build directories, so later runs build incrementally.

## Golden references

The engine's numbers are checked against llama.cpp running the same model. `tools/golden.sh`
builds a small dump tool against the llama.cpp tree and runs a prompt through the CPU backend,
writing every named intermediate (per layer visit: Q, K, V, attention output, router logits and
choices, expert output, residual stream; then the final norm and logits) as a tensor file:

```sh
tools/golden.sh ~/models/inkling2/golden/q4km-cpu-france
RIFOSH_GOLDEN_DIR=~/models/inkling2/golden/q4km-cpu-france ctest --preset asan -L model
```

The file format is specified in `src/rf_tensor_file.h`. Each dump has `index.tsv` (every tensor
in evaluation order with its shape) and `meta.tsv` (model, llama.cpp commit, tokens per step).
Dumps stay outside the repository. Pass `--filter .` for every named tensor, `-n` for more
decode steps, `-p` for another prompt (`-f` for one from a file; special tokens such as
`<|end_message|>` are parsed) and `--top K` to keep each step's K largest logits.

`test_forward_long` checks rifosh past the window layers' 1024 keys against two long dumps
without tensors (`RIFOSH_GOLDEN_LONG_DIR`; notes/2026-12-04-long-golden.md):

```sh
L=~/models/inkling2/golden/long
tools/golden.sh $L/prompt -f tools/fixtures/golden_long_prompt.txt -n 512 --top 16 --filter '^$'
tools/golden.sh $L/decode -f tools/fixtures/golden_long_decode.txt -n 1200 --top 16 --filter '^$'
```

## Benchmarks

```sh
tools/bench.sh             # fail if a metric is more than 5% worse than bench/baseline.json
tools/bench.sh --update    # record the current numbers as the baseline
```

A benchmark is an executable registered with `rifosh_add_bench` in `bench/CMakeLists.txt` that
prints one JSON object per metric with `--json`. A metric that disappears from the results
also fails. The baseline belongs to this machine; update it deliberately, in the same commit
as the change that moved it.

`bench_bandwidth` measures GPU read bandwidth on each kind of memory; run it by hand with
`--verbose` to see every grid size.

## Writing tests

Unit tests live in `tests/` and use the small harness in `tests/rf_test.h`:

```c
#include "rf_test.h"

RF_TEST(adds_small_numbers)
{
    RF_CHECK_INT_EQ(1 + 1, 2);
}
```

Register the file in `tests/CMakeLists.txt` with `rifosh_add_test(test_name test_name.c)`.
A test executable takes a substring to select cases, and `--list` to print them:

```sh
build/asan/tests/test_cursor short_read
```

For numeric code, `RF_CHECK_NEAR` and `RF_CHECK_F32_ARRAY_NEAR` compare with an absolute and
a relative tolerance and treat any NaN or stray infinity as a failure. `RF_SKIP` marks a test
executable "Not Run" when what it needs is missing.

Every GPU kernel gets a test in `tests/gpu/` that checks its output against a CPU reference
on awkward sizes and grids. Sanitizers do not reach into kernels (gfx1151 has no xnack, so no
device-side AddressSanitizer), so these tests and the golden comparisons are what catch kernel
bugs.

`tests/canary.c` is deliberately broken code. In a sanitizer build CTest runs it once per bug
class and passes only when the sanitizer reports the bug, so a build that has lost its
instrumentation fails.

## Fuzzing

Anything that parses bytes from a file gets a fuzz target: `fuzz/fuzz_<name>.c`, seeds in
`fuzz/corpus/<name>/`, and one line `rifosh_add_fuzzer(<name>)` in `fuzz/CMakeLists.txt`.

```sh
tools/fuzz.sh tensor_file 300   # fuzz for 300 seconds
```

A crashing input is written to `build/fuzz/artifacts/<name>/`. Once the bug is fixed, copy
that file into `fuzz/corpus/<name>/`: every preset replays the whole corpus as an ordinary
test, so the crash stays fixed under every compiler and sanitizer.

## Coverage

```sh
tools/coverage.sh               # summary, and HTML in build/coverage/html/
tools/coverage.sh 90            # also fail below 90% line coverage
```

Coverage is of host C only.

## Toolchain notes

- **Sanitizers with HIP need upstream clang.** ROCm's clang 22 registers string-literal
  globals twice when ASan and UBSan are combined, and ASan then aborts every test with a
  false `odr-violation`. The `asan` preset therefore compiles HIP with the system clang, which
  targets gfx1151 against the same ROCm; CMake refuses a sanitizer build with ROCm's clang.
- **Sanitizer flags reach HIP files as `-Xarch_host`**, host side only.
- **LeakSanitizer ignores the HSA runtime's own allocations** (`__lsan_default_suppressions` in
  `tests/rf_test.c`, so it applies when a test binary is run by hand too); it frees
  nothing at exit. GPU memory is not malloc memory, so LSan does not see GPU leaks at all.
- **MemorySanitizer and ThreadSanitizer builds have no GPU code**: the ROCm runtime is not
  instrumented, which MSan cannot tolerate and which floods TSan.
- **Use pthreads, not C11 `<threads.h>`**: ThreadSanitizer cannot intercept glibc's
  `thrd_create` and crashes on the first thread.

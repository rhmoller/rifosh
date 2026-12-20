# rifosh

**Run Inference Fast On Strix Halo.** A from-scratch inference engine for mixture-of-experts
models on one machine: a Strix Halo box (Ryzen AI Max+ 395, Radeon 8060S, gfx1151, 128 GB of
unified memory). Host code in C23, GPU kernels in HIP, no dependencies beyond ROCm.

The machine sets the rules. Every byte of weights a token needs comes over a ~240 GB/s memory
bus (notes/LEARNINGS.md 3.1), so decode speed is read bandwidth: each kernel is measured
against the bytes it must read, and the model's numbers are checked against llama.cpp's, tensor
by tensor. What is known about the models and the machine is in
[notes/LEARNINGS.md](notes/LEARNINGS.md); where the work stands is in
[notes/progress.md](notes/progress.md).

New here? [How rifosh works](docs/architecture.md) explains the theory an inference engine
rests on and how the code is laid out around it, with diagrams; [HIP in rifosh](docs/hip.md)
explains the GPU programming model the kernels are written in.

## Models

| Model | File | Speed (single stream) | Status |
|---|---|---|---|
| Inkling 2 Mini | `Inkling-2-Mini-Q4_K_M.gguf`, DSpark drafter `dspark-Inkling-2-Mini-Q8_0.gguf` | decode 51 tok/s, 55-116 with the drafter; prompt ~1740 tok/s | tuned |
| Qwen4 35B-A3B | `Qwen4-35B-A3B-Q4_K_M.gguf`, MTP drafter `mtp-Qwen4-35B-A3B-Q4_K_M.gguf` (the head of 2026-12-07, quantized as [the notes](notes/2026-12-12-qwen4-drafters.md#the-drafters) say) or DFlash2 drafter `Qwen4-35B-A3B-DFlash2-BF16.gguf` | decode 61 tok/s; with the MTP drafter 75-103 greedy, 77 on an agent's sampled requests; with DFlash2 73-115 greedy, 60 on the agent's ([notes](notes/2026-12-12-qwen4-drafters.md)); prompt ~1890 tok/s | tuned ([notes](notes/2026-12-05-qwen4.md)) |
| NemoChonk Nano 95B-A7B Preview | `NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf`, its two published files merged with llama.cpp's `llama-gguf-split --merge` | decode 34.3 tok/s, 31.3 at a 9000-token context (not measured again); with its MTP drafter (`mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`, exported from Mistral's safetensors as [the notes](notes/2026-12-18-nemochonk-drafter.md#the-file) say) 45.3-62.1 greedy, 40.9-57.7 sampled at temperature 0.7 (the drafter also picks from the context's tokens); prompt ~1000 tok/s, 897 over 9000 tokens | tuned ([notes](notes/2026-12-18-nemochonk-engine.md), [attention](notes/2026-12-18-nemochonk-attention.md), [launches](notes/2026-12-18-nemochonk-launches.md), [drafter](notes/2026-12-18-nemochonk-drafter.md), [batches](notes/2026-12-18-nemochonk-batch-experts.md), [expert kernels](notes/2026-12-18-nemochonk-expert-kernels.md), [sampler and drafts](notes/2026-12-18-sampler-and-drafts.md), [slots](notes/2026-12-19-prefill-cancel-and-nemochonk-slots.md)) |

They are the stock GGUF files llama.cpp runs; rifosh picks the model by the file's
`general.architecture`. Each forward pass is written for its model (Inkling's looped layers
and tiered attention; Qwen4's Gated DeltaNet, hyper-connections, per-layer embeddings and
sparse attention; NemoChonk's wide residual streams, GDP and latent experts), and each gives
llama.cpp's greedy tokens. NemoChonk's attention is dense: llama.cpp's sparse selection keeps
every position up to 2048, so the two agree there and not past it. Text only: no model's
vision input is supported.

The list is a curation of the best models for Strix Halo, and it grows slowly: a model is
added once it earns its place, and none is dropped while it is still being evaluated against
the others. Adding one is a forward pass of its own and one file behind the engine
(`src/rf_engine_model.h`: its architecture, drafting defaults and calls; a line in
`rf_families.c`'s list); the server, chat API and caches are shared. What the engine asks of
a family is a test: the family suite (`tests/family_suite.h`), which a model joins with one
small file naming its files (`tests/model/suite_<model>.c`).

## Running

Build, then generate greedily from text (tokenized as llama.cpp tokenizes it) or token ids,
printing the text and the timing:

```sh
cmake --workflow --preset release
build/release/src/rifosh generate path/to/Inkling-2-Mini-Q4_K_M.gguf -p "The capital of France is" -n 40
build/release/src/rifosh generate path/to/Qwen4-35B-A3B-Q4_K_M.gguf -p "The capital of France is" -n 40
build/release/src/rifosh generate path/to/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf -p "<s>The capital of France is" -n 40
build/release/src/rifosh generate path/to/Inkling-2-Mini-Q4_K_M.gguf 371,151451,149879,151194,149884 -n 40
```

`-f FILE` reads the prompt from a file. Special tokens written in it are parsed, so a chat
turn is `<|message_user|><|content_text|>...<|end_message|><|message_model|><|content_text|>`
for Inkling, `<|im_start|>user\n...<|im_end|>\n<|im_start|>assistant\n<think>` for Qwen4,
`<s>[MODEL_SETTINGS]{"reasoning_effort": "low"}[/MODEL_SETTINGS][INST]...[/INST]` for
NemoChonk (`<s>` written out: nothing is added to a prompt).

`--draft DRAFTER` decodes with a drafter, Inkling's DSpark, Qwen4's MTP head or Qwen4's
DFlash2 (picked by the file's `general.architecture`), or NemoChonk's MTP head (the same
tokens, more of them per pass), tuned with `--draft-n N` and `--draft-p-min P`; `--context N`
sets the KV cache length (default 4096); `--tier-top K` (and `--tier-tail`) turns on Inkling's
two-tier global attention past ~32K; `--llama-rounding` rounds every matmul input as
llama.cpp's CPU backend does, for comparing with its golden dumps. `rifosh tokenize MODEL FILE`
prints `FILE` as comma-separated token ids without touching the GPU.

## Serving

`rifosh serve` puts models behind the OpenAI API, for any OpenAI-compatible client. Its
defaults are for a coding agent: a context of 131072 tokens and 2 conversations cached (the
agent and one subagent). Name the models once in the models file, `~/.config/rifosh/models.conf`
(or `$RIFOSH_CONFIG`), with the drafter each is fastest with:

```ini
# Qwen4 with its MTP head of 2026-12-07: 77 tok/s on an agent's requests, DFlash2 60, none 57
[qwen4]
model = ~/models/qwen4-35b-a3b/Qwen4-35B-A3B-Q4_K_M.gguf
draft = ~/models/qwen4-35b-a3b/mtp-1207/mtp-Qwen4-35B-A3B-Q4_K_M.gguf

[inkling]
model = ~/models/Inkling-2-Mini-Q4_K_M.gguf
draft = ~/models/dspark-Inkling-2-Mini-Q8_0.gguf

[nemochonk]
model = ~/models/nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf
draft = ~/models/nemochonk/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf
```

Then the name is enough:

```sh
build/release/src/rifosh serve qwen4
build/release/src/rifosh serve qwen4 inkling   # both: a request's "model" picks one
build/release/src/rifosh serve                 # every model of the file
build/release/src/rifosh models          # the names, their files, and which are missing
build/release/src/rifosh serve path/to/Qwen4-35B-A3B-Q4_K_M.gguf --context 32768   # a file works too
```

A setting is a flag of `serve` without its dashes (`context = 65536`, `slots = 4`, `port = 8081`,
`alias = ...`, `draft-n = 5`); a flag on the command line wins over it, and `--no-draft` leaves
the file's drafter out. `~/` is the home folder and a relative path the models file's folder.
The name is the model's id in the API. Sampling is the model's own (its file's `general.sampling.*`) unless a request says otherwise.
At 131072 tokens a slot takes 4.0 GiB for Qwen4 with its MTP head (4.2 with DFlash2), 6.3 GiB
for Inkling with DSpark (2 slots: 29.6, 30.2 and 29.4 GiB with the weights, by `rocm-smi`),
and ~1.5 GiB for NemoChonk with its MTP head.

With several models, `/v1/models` lists them all, and a request's `model` picks one by its id
or its file's name (none: the first; another: a 404). The first is loaded at the start, each
other one at its first request (Inkling 1.9 s from the page cache, 6.9 s from disk), and then
stays: Qwen4 and Inkling together take 63.4 GiB, and a request goes from one to the other
without waiting. A model that cannot be loaded unloads the other used longest ago, with its
cached conversations, and tries again. A flag on the command line is every model's; `--draft`
and `--alias` name one model's files, so with several they go in the models file.

- `POST /v1/chat/completions`: messages, tools, `reasoning_effort`, streamed or not. The
  prompt is the model's own chat template (NemoChonk's: llama.cpp's `mistralai-NemoChonk.jinja`,
  as the file's own has no tools), written out in C and checked byte for byte against
  jinja2's rendering of it; the answer comes back split into `reasoning_content`, `content`
  and `tool_calls`. When streamed, `delta.tool_calls` are emitted incrementally as tokens
  arrive across all three formats ([notes](notes/2026-12-20-stream-tool-calls.md)). `tool_choice`
  `"auto"` or `"none"` (no tools offered); other values, `response_format` other than text,
  `logprobs` and `n` above 1 are refused with a 400.
- `POST /v1/completions`: a raw prompt, as text or token ids.
- `GET /v1/models`, `GET /health`: answered during a reply too.

Web pages may not call the server: a request that names an `Origin` (a browser sends one for
a page's script) is refused with a 403, so that a site open in the browser cannot run the
models, read their answers or push the cached conversations out. `--cors ORIGIN` lets the
pages of one origin call (`https://host:port`, or `*` for any), and only then do answers
carry CORS headers. Clients that are not browsers send no `Origin` and are not affected.

Requests run one at a time; between the tokens of a reply and between the chunks of a long
prefill the server answers the others' `GET`s (a client that has no room left for its answer
waits until the reply ends: the reply waits for no client), sends `: prefill done/total`
progress comments on streams, and stops if its client has left (keeping whatever prefix was
already prefilled in the cache). The server keeps several conversations cached (`--slots`,
default 2): a request that continues one of them (the next turn) reuses it, as does one that
resends or edits its last reply, and a new one takes the slot used longest ago. With a
drafter loaded, every request drafts, sampled ones too (the same tokens as without it, more
of them a pass). Options: `--host`, `--port` (default 127.0.0.1:8080), `--context` (default
131072), `--slots` (default 2), `--alias` (the model's id in the API), `--draft`, `--no-draft`,
`--draft-n`, `--draft-p-min`, `--cors` (above). The log, with timings for each request, goes
to stderr.
A reply that fails part way (a forward pass that fails, or no memory for some of it) is a 500;
streamed, it ends with an `{"error": ...}` event in place of a `finish_reason` and `[DONE]`.
A connection idle for 120 s is closed, as is a client that takes nothing of a response that long.
A client that asks for it (`Expect: 100-continue`, as curl does past 1 MiB) is sent a `100
Continue` before its body.
See [notes/2026-12-05-server.md](notes/2026-12-05-server.md).

## Requirements

CMake 3.28+, Ninja, clang (with compiler-rt, clang-tidy, clang-format, llvm-cov), gcc, cppcheck,
python3, jq, and ROCm 10.2 or later in `/opt/rocm` (its clang 24 builds everything with GPU
code; the system clang builds the host-only presets and lends its clang-tidy, clang-format and
llvm-cov). For golden dumps, a llama.cpp tree that runs the model,
built with HIP (default `~/code/3rdparty/llama.cpp/build-hip`, with Inkling 2 support; for
Qwen4 or NemoChonk, a llama.cpp checkout that supports it through `LLAMA_CPP_DIR`).

## Layout

| Path | What |
|---|---|
| `src/` | The engine. Host C23; kernels go in `.hip` files with small `extern "C"` launchers. Inkling's forward pass is `rf_inkling_forward`, Qwen4's `rf_qwen4_forward`, NemoChonk's `rf_nemochonk_forward`; `rf_engine` puts each behind the server (`rf_server`, `rf_http`, `rf_chat`), through one `rf_engine_<model>.c` each. |
| `tests/` | Unit tests (`rf_test.h` harness) and the golden dumps' reader (`rf_tensor_file.h`); `tests/toy/` a model family without a model or a GPU, which the engine's and the server's tests run on; `tests/gpu/` GPU tests; `tests/model/` model tests. |
| `fuzz/` | libFuzzer targets for everything that parses bytes, with seed corpora. |
| `bench/` | Benchmarks, compared against `bench/baseline.json`. |
| `tools/` | The gate (`check.sh`) and its checks, fuzzing, coverage, mutation, benchmarks (`bench.sh`, `alternate.py`, `budget.py`), and the golden-dump tool. |
| `docs/` | Explainers: [how rifosh works](docs/architecture.md) and [HIP in rifosh](docs/hip.md). |
| `notes/` | The notebook: findings and progress, one dated entry per piece of work. |

## Building and testing

Each preset is a build flavour in `build/<preset>/`. A workflow configures, builds and runs the
tests:

```sh
cmake --workflow --preset asan
```

| Preset | Compiler | GPU code | What it checks |
|---|---|---|---|
| `asan` | ROCm clang | yes | AddressSanitizer, LeakSanitizer and UBSan on host code. The everyday build. |
| `msan` | clang | no | MemorySanitizer: reads of uninitialised memory. |
| `tsan` | clang | no | ThreadSanitizer: data races. |
| `release` | ROCm clang | yes | The tests against optimised code; the benchmarks run from here. |
| `gcc` | gcc + ROCm clang | yes | A second compiler's warnings plus `-fanalyzer` on C, optimised. |
| `tidy` | ROCm clang | yes | clang-tidy (with the Clang Static Analyzer) on C and on HIP. |
| `coverage` | ROCm clang | yes | llvm-cov instrumentation of host C; use `tools/coverage.sh`. |
| `fuzz` | clang | no | libFuzzer with AddressSanitizer and UBSan; use `tools/fuzz.sh`. |

"clang" is the system clang (23); "ROCm clang" is AMD's clang 24 in `/opt/rocm/lib/llvm` (ROCm
10.2), the compiler llama.cpp's HIP build uses. Every build with GPU code uses ROCm clang: the
system clang cannot link ROCm 10.2's device libraries. Its tools that ROCm does not ship
(clang-tidy, clang-format, llvm-cov) are the system's.

Warnings are errors in every preset, and any sanitizer report fails the test that produced it.
Every non-Release HIP preset (`asan`, `gcc`, `tidy`, `coverage`) builds kernels at `-O3`, as
`release` does: there is no device-side sanitizer to help, `-O0` kernels made the model tests
~50× slower, and `RelWithDebInfo`'s `-O2 -g` put kernels in scratch (`asan` builds host code
at `-O1 -g3`; `tidy` and `coverage` leave it unoptimised).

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
| Model | `model` | every preset | Inkling: `RIFOSH_GOLDEN_DIR` (a golden dump), and for the whole-model tests `RIFOSH_MODEL` (the GGUF), `RIFOSH_DRAFT` (the drafter) and `RIFOSH_GOLDEN_LONG_DIR` (the long dumps). Qwen4: `RIFOSH_QWEN4` (the GGUF), `RIFOSH_QWEN4_MTP` (the drafter), `RIFOSH_QWEN4_GOLDEN_DIR`, `RIFOSH_QWEN4_QSA_GOLDEN_DIR` (a long-prompt dump), `RIFOSH_QWEN4_MTP_GOLDEN_DIR` (the drafter's dump), `RIFOSH_QWEN4_DFLASH` (the DFlash2 drafter) and `RIFOSH_QWEN4_DFLASH_GOLDEN_DIR` (its dump). NemoChonk: `RIFOSH_NEMOCHONK` (the GGUF, its two files merged), `RIFOSH_NEMOCHONK_MTP` (the drafter, exported as [its notes](notes/2026-12-18-nemochonk-drafter.md#the-file) say), `RIFOSH_NEMOCHONK_GOLDEN_DIR` and `RIFOSH_NEMOCHONK_MTP_GOLDEN_DIR` (the drafter's dump). Else "Not Run"; the gate sets each that is unset to its default path if that exists (they are listed at the top of `tools/check.sh`) and names the ones still unset |
| Benchmarks | none (not CTest) | `tools/bench.sh` | the GPU, a quiet machine |

Select by label with CTest, e.g. `ctest --preset asan -L gpu` or `-LE model`. The few tests that
take most of the suite's time also carry the label `slow`; `-LE slow` leaves them out while
iterating. CTest runs 8 tests at a time; GPU tests hold the resource lock `gpu`, so they run one
at a time, alongside CPU tests.

## The gate

```sh
tools/check.sh [quick|commit|full] [--changed|--all] [--keep-going] [--snapshot]
```

runs the checks cheapest first, stops at the first failure, and ends with a pass/fail line and
the time of each step. `quick` and `commit` do nothing and exit 0 when every uncommitted change
is only to `docs/`, `notes/`, a top-level `*.md` file or `LICENSE`.

| Tier | What | When |
|---|---|---|
| `quick` | format check, cppcheck, module boundaries, the release build, its unused exports and its launchers' tests, its tests without `slow` | while iterating |
| `commit` (default) | format check, cppcheck, module boundaries, every preset built (so gcc `-fanalyzer` and clang-tidy too), release's unused exports and launchers' tests, then of the tests whose inputs changed (`--changed`, its default): release's but the long one (label `long`), asan's, msan's and tsan's but the model tests (label `model`, which release runs), and the fuzz corpus replay | before each commit, and all a merge to `main` needs |
| `full` | every preset's every test, plus gcc's tests, each fuzz target for 10 seconds (`RIFOSH_FUZZ_SECONDS`), the coverage report, the surviving mutants against their baseline and the benchmark comparison (`RIFOSH_SKIP_BENCH=1` leaves it out); 20 minutes and more, with the GPU to itself | at most once a week, or when asked for; never a condition for committing or merging |

The `tidy` preset is built but its tests are not run: they would repeat asan's without the
sanitizers.

Three checks keep the shape of `src/`, each a ratchet: what is there now passes, and a known
exception is a line with its reason, which fails once it is no longer needed.

- **Module boundaries** (`tools/layers.py`, no build needed). Every file of `src/` is in one
  module, and a module includes only what its rules allow: the models know nothing of
  each other, shared code knows none of them (a model meets the engine only in its
  `rf_engine_<model>.c`), the server and `main.c` reach a model only through the engine, and
  each model's kernels include only shared kernel headers and their own. No include cycles.
  A new file needs a module there; `--graph` prints the module graph.
- **Unused exports** (`tools/exports.py`, on the release build's objects). An external symbol
  of `src/` that no other file of `src/` uses must be made static, deleted, or listed in
  `KEPT` with why: a reference kernel the fused ones are tested against, a seam for fuzzing,
  one module's interface its unit test calls.
- **Launchers' tests** (`tools/launchers.py`, on the same objects). Every function a kernel
  file exports is called by a test in `tests/gpu/`, or listed in `UNTESTED` with why. Whether
  the test holds it to a CPU reference on awkward sizes is still the reviewer's to see.

- `--changed` runs only the tests whose inputs changed since they last passed in that preset:
  the test executable, which Ninja relinks when anything compiled into it changes, and the
  sources or corpus named on its command line (`tools/changed_tests.py`). A documentation-only
  change runs no tests; a kernel change runs no msan or tsan tests, as those builds have no GPU
  code. It does not track the environment (`RIFOSH_MODEL` and the like) or `tests/data`. After
  changing those, run with `--all`. The commit tier's default; `--all` runs every test of the
  tier.
- `--keep-going` runs every step after a failure.
- `--snapshot` runs the gate in a second worktree (`../rifosh-gate`, or `RIFOSH_GATE_TREE`)
  holding the current tree, uncommitted and untracked files included. You can go on editing
  while it runs. The worktree keeps its build directories, so later runs build incrementally.

The summary also notes the kernels at 230 or more of the 256 VGPRs a wave has, which one small
change or a new compiler can tip into spilling (`kernels.no_scratch` reads the kernels the
build links and fails on any scratch), and names those new since the last run that checked
the kernels: `build/release/kernel-registers.txt`. No build's kernels may use scratch, the
Debug presets' included.

## Golden references

The engine's numbers are checked against llama.cpp running the same model: Inkling, Qwen4 or
NemoChonk. `tools/golden.sh`
builds a small dump tool against the llama.cpp tree and runs a prompt through the CPU backend,
writing every named intermediate (per layer visit: Q, K, V, attention output, router logits and
choices, expert output, residual stream; then the final norm and logits) as a tensor file:

```sh
tools/golden.sh ~/models/inkling2/golden/q4km-cpu-france
RIFOSH_GOLDEN_DIR=~/models/inkling2/golden/q4km-cpu-france ctest --preset asan -L model
```

The file format is specified in `tests/rf_tensor_file.h`. Each dump has `index.tsv` (every tensor
in evaluation order with its shape) and `meta.tsv` (model, llama.cpp commit, tokens per step).
Dumps stay outside the repository. Pass `--filter .` for every named tensor, `-n` for more
decode steps, `-p` for another prompt (`-f` for one from a file; special tokens such as
`<|end_message|>` are parsed) and `--top K` to keep each step's K largest logits.

For Qwen4, point the script at llama.cpp master and the model (`--ubatch N` sets how many tokens
llama.cpp takes at a time, which changes its own numbers; notes/2026-12-05-qwen4.md); NemoChonk
uses a llama.cpp checkout with `nemochonk` support (notes/2026-12-18-nemochonk-start.md):

```sh
LLAMA_CPP_DIR=~/code/3rdparty/llama.cpp-master GOLDEN_BUILD=build/golden-master \
    RIFOSH_MODEL=$RIFOSH_QWEN4 tools/golden.sh ~/models/qwen4-35b-a3b/golden/cpu-france --filter .
GOLDEN_BUILD=build/golden-nemochonk RIFOSH_MODEL=$RIFOSH_NEMOCHONK \
    tools/golden.sh ~/models/nemochonk/golden/cpu-france --filter . --top 8 -n 3
```

`--mtp MTP.gguf` adds the MTP drafter's passes (the prompt's catch-up, then `-n` draft steps)
for `test_qwen4_mtp` (`RIFOSH_QWEN4_MTP_GOLDEN_DIR`), and for NemoChonk's `test_nemochonk_mtp`
(`RIFOSH_NEMOCHONK_MTP_GOLDEN_DIR`, made with `--filter . --top 8 -n 3 --mtp` on the merged
file and its drafter):

```sh
LLAMA_CPP_DIR=~/code/3rdparty/llama.cpp-master GOLDEN_BUILD=build/golden-master \
    RIFOSH_MODEL=$RIFOSH_QWEN4 tools/golden.sh ~/models/qwen4-35b-a3b/golden/cpu-mtp --filter . \
    --mtp $RIFOSH_QWEN4_MTP -n 3 --top 8 -p "The capital of France is"
```

`--dflash2 DFLASH2.gguf` dumps the DFlash2 drafter instead (the model's pass and what it
leaves in the drafter's caches, then `-n` rounds of a block, its drafts and their
probabilities) for `test_qwen4_dflash` (`RIFOSH_QWEN4_DFLASH_GOLDEN_DIR`). The drafter's GGUF
is made from RadixArk's safetensors (notes/2026-12-10-dflash2.md):

```sh
LLAMA_CPP_DIR=~/code/3rdparty/llama.cpp-master GOLDEN_BUILD=build/golden-master \
    RIFOSH_MODEL=$RIFOSH_QWEN4 tools/golden.sh ~/models/qwen4-35b-a3b/golden/cpu-dflash2 --filter . \
    --dflash2 $RIFOSH_QWEN4_DFLASH -n 3 -p $'def fibonacci(n):\n    """Return the n-th Fibonacci number."""\n'
```

`test_forward_long` checks rifosh past Inkling's window layers' 1024 keys against two long dumps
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
`--verbose` to see every grid size. `bench_moe` and `bench_ops` replay a decoded Inkling
token's expert products and small kernels, `bench_qwen4` a Qwen4 token's mixers and MoE blocks
and a prefill pass's largest products, and `bench_nemochonk` NemoChonk's MXFP4 routed experts
(single token and grouped batch of 4) and MQA attention (16K decode and 8K prefill), each on
weights of the model's sizes.

Whether a change is faster is not read off one run of each: the machine drifts by more than
most changes are worth.

```sh
tools/alternate.py bench_moe                 # the tree against HEAD, in turns
tools/alternate.py --base main --rounds 8 bench_qwen4
```

builds the base commit in a worktree of its own (`../rifosh-base`, or `RIFOSH_BASE_TREE`) and
runs the benchmark of both in turns, base tree tree base, then tree base base tree. For each
metric it prints the medians, the change, and the noise (how far two runs of one binary were
apart within a round), and says "better" or "worse" only when every round agrees by more than
that.

Where a token's time goes comes from a kernel trace:

```sh
tools/budget.py --rows tools/budget/inkling.rows -- \
    build/release/src/rifosh generate "$RIFOSH_MODEL" -p "The capital of France is" -n 64
```

runs the command under `rocprofv3`, cuts the trace into passes, and prints the decode
budget's table for a note: each row's launches and kernel time a token, then the gaps and the
span. A row is a kernel, or with `--rows` what a file folds into one
(`tools/budget/<model>.rows`); a kernel no row names keeps a row of its own.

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

A property is a case that holds for every input of a kind, checked on generated ones:

```c
RF_PROPERTY(strings_parse_back_to_their_bytes, 500)
{
    char s[48];
    const size_t n = rf_gen_utf8(gen, s, sizeof s);
    /* write s as JSON, parse it, compare */
}
```

The body runs 500 times, each with `gen` seeded from the case's name and the run's index, so
the inputs are the same on every run of the suite. `gen->size` grows from 0 to 100 over the
runs and bounds the lengths `rf_gen_length`, `rf_gen_utf8` and the rest pick, so the first
failing run is usually a small input (there is no other shrinking). A failure names its seed
and run: `RIFOSH_SEED=SEED:RUN` runs that input alone, `RIFOSH_SEED=random` searches from a new
seed, and `RIFOSH_RUNS=K` runs every property K times as often. The properties so far are
round trips and models: JSON strings, doubles and documents (`test_json`), models config files
(`test_config`), request heads and their prefixes (`test_http`), the cursor against a position
in a buffer (`test_cursor`), byte-level vocabulary decoding (`test_vocab`), tokenizing then
decoding (`test_tokenizer`), and DFlash2's lattice walk (`test_qwen4_dflash_walk`).

Every GPU kernel gets a test in `tests/gpu/` that checks its output against a CPU reference
on awkward sizes and grids. Sanitizers do not reach into kernels (gfx1151 has no xnack, so no
device-side AddressSanitizer), so these tests and the golden comparisons are what catch kernel
bugs.

`tests/canary.c` is deliberately broken code. In a sanitizer build CTest runs it once per bug
class and passes only when the sanitizer reports the bug, so a build that has lost its
instrumentation fails.

The engine and the server are tested without a model, on the toy family (`tests/toy/`): a
family whose next token is a function of the text so far, so every expected answer is exact.
A prompt can script the reply (`say:TEXT`), and the toy's controls make its drafter wrong,
unsure, silent or behind, a pass fail, a buffer fail, a pass slow. `rifosh_toy` is `rifosh`
with the toy as its only family.

- `tests/family_suite.c` is what the engine asks of any family: drafted, stopped, continued,
  restored or cloned, it gives the tokens of plain decoding. `test_family_toy` runs it in
  every preset; `test_family_inkling`, `test_family_qwen4`, `test_family_qwen4_dflash` and
  `test_family_nemochonk` on the models (labels `model`, `gpu`, `slow`).
- `tests/test_engine_toy.c` is the engine itself, with a family that records what it is
  asked.
- `tests/test_server_toy.py` is `rifosh_toy serve` over HTTP, in four groups that run side by
  side (`requests`, `caches`, `failures`, `connections`), in every preset.
  `tests/model/test_server.py` keeps what only a model shows. Both use `tests/serving.py`.

## Fuzzing

Anything that parses bytes from a file or a socket gets a fuzz target: `fuzz/fuzz_<name>.c`,
seeds in `fuzz/corpus/<name>/`, and one line `rifosh_add_fuzzer(<name>)` in
`fuzz/CMakeLists.txt`. `fuzz_serve` is the whole server on the toy family: an input is what a
client sends on a connection, and all the server answers must be whole responses.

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

## Mutation testing

Coverage says a line ran; mutation testing says whether the tests would notice it going wrong.

```sh
tools/mutate.py src/rf_json.c            # every mutant of one file
tools/mutate.py --function rf_http_parse src/rf_http.c
tools/mutate.py --baseline               # every module listed in it, as the full gate runs it
```

It walks a file's syntax tree (libclang) for the places a small bug could go: a relational
operator turned into its neighbour or its negation, `+` into `-`, `&&` into `||`, a compound
assignment reversed, a `!` dropped, `++` into `--`, `true` into `false`. Each mutant is built
in a copy of the tree (`build/mutate/w<i>/`, the `mutate` preset: host only, ASan and UBSan,
no `-Werror`) and the tests of that file run (`TESTS` in the script). The working tree is
never written. A survivor is a bug the tests would miss, or a change that changes nothing (an
equivalent mutant): those stay listed in `tests/surviving_mutants.txt`, each with why, and
`--baseline` fails on a survivor not listed there and on a listed one that now dies. The
first run builds the copies (a minute each, 8 at a time by default); after that, a mutant
takes about a second (the server's far longer: its tests start servers and wait on real
clocks; its 570 took 1163 s with `--jobs 16`). Host C only: the kernels are held to their CPU references and the golden dumps
instead.

## Toolchain notes

- **Sanitizers with HIP need ROCm's clang 24.** Its clang 22 registered string-literal
  globals twice when ASan and UBSan were combined, and ASan then aborted every test with a
  false `odr-violation`; the `asan` preset used the system clang then. From ROCm 10.2 the
  system clang (23) cannot link ROCm's device libraries, and ROCm's clang 24 has no such bug;
  CMake refuses a sanitizer build with ROCm's clang before 24.
- **Device code is generated file by file (`-fno-offload-lto`).** clang 24's offload driver
  (the only one it has) links the device code with full LTO by default, and that pipeline put
  40 of the 275 kernels in scratch, every MoE one among them.
- **Sanitizer flags reach HIP files as `-Xarch_host`**, host side only.
- **LeakSanitizer ignores the HSA runtime's own allocations** (`__lsan_default_suppressions` in
  `tests/rf_test.c`, so it applies when a test binary is run by hand too); it frees
  nothing at exit. GPU memory is not malloc memory, so LSan does not see GPU leaks at all.
- **MemorySanitizer and ThreadSanitizer builds have no GPU code**: the ROCm runtime is not
  instrumented, which MSan cannot tolerate and which floods TSan.
- **Use pthreads, not C11 `<threads.h>`**: ThreadSanitizer cannot intercept glibc's
  `thrd_create` and crashes on the first thread.

## License

MIT: see [LICENSE](LICENSE).

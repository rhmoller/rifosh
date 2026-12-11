# Critical Codebase & Architecture Review (2026-12-11)

A whole-codebase review of `rifosh` focused on three goals:
1. Finding opportunities to share and reuse more code.
2. Designing a cleaner architecture that makes adding new model families low-friction.
3. Making it easy to share and port performance wins across models without regressing gfx1151 ISA quality or register budgets.

All performance projections below are code-reading estimates **(not measured)** unless citing an earlier entry in `notes/`. Any kernel refactoring must preserve `tools/no_scratch.sh` (zero scratch), `tools/kernel_code.sh` (identical hashes on pure moves/splits), `-ffp-contract=on`, and `tools/bench.sh`.

**Amended the same day.** This entry now also holds a second review, made in the session that
wrote [backlog.md](backlog.md): the layers as `tools/layers.py` has them, and what the server,
the model contract and the measuring tools lack (1.6, 1.7). Section 2 opens with the target
architecture's high-level design, which joins the two; sections 3 to 5 are corrected against
the notes and the source. Four of section 4's claims were read again in the source and are
marked there. The other line references are the first review's and were not rechecked.

---

## Executive Verdict

`rifosh` has unusually strong engineering discipline: empirical measurement against hardware bandwidth (`notes/`), golden tensor verification, mutation testing, zero-scratch enforcement (`tools/no_scratch.sh`), ISA hash verification (`tools/kernel_code.sh`), and static module boundaries (`tools/layers.py`).

However, from a code-reuse and extensibility standpoint, **the codebase is currently structured as two parallel vertical stacks (Inkling and Qwen4) joined only by a thin bottom (`rf_loader`, parts of `gemm.hip`/`moe_q4_k.hip`) and a thin top (`rf_engine`, `rf_spec_run`, `rf_server`)**. Everything in the middle—GPU primitives, matvec/MoE/attention kernels, host orchestration, scratch management, chat templates, benchmarks, and golden test harnesses—was copied or specialized per model as Qwen4 and DFlash2 were added.

Two consequences follow directly from this shape:
1. **Adding a 3rd model family currently ripples across 13+ subsystems** (engine, chat structs/dispatch, tokenizer, CLI, server snapshot logic, `layers.py`, `exports.py`, CMake, benchmarks, golden tests) and requires re-implementing ~2,000–3,000 lines of host/kernel plumbing.
2. **Performance wins stay trapped in the model where they were discovered**, because reusable micro-architectural optimizations (`address_space(1)`, wave-per-row norms, `pair_sum`, multi-row-per-wave input reuse, wave-shuffle reductions, batched 2-pass radix select, multi-segment projection batching, static scratch aliasing, ring-buffered rewind) are fused directly into model-specific files rather than composed from shared header-only primitives.

---

## 1. Architectural Root Causes

### 1.1 Inverted Kernel Boundaries (`src/kernels/` & `tools/layers.py`)

In `tools/layers.py:45-72`:
- Generic, model-agnostic kernels are classified as **model-specific**:
  - `src/kernels/ops.hip` is in `kernels_inkling` even though it defines every shared `rf_ops.h` kernel (`rf_rms_norm`, `rf_matvec_q6_k*`, `rf_round_input`, `rf_argmax_rows`, `rf_add`, `rf_mul_sigmoid`) plus `rf_moe_group`.
  - `src/kernels/draft.hip:81-149` (`kernels_inkling`) owns the engine's only dense Q8_0 matvec (`rf_matvec_q8_0_tokens`).
  - `src/kernels/qwen4.hip` (`kernels_qwen4`) owns the only batched BF16/F32 matvecs, Q6_K MoE matvec, `norm_rows_kernel`, `top_prob`, and `round_bf16`.
  - `src/kernels/qwen4_prefill.hip:321-460` (`kernels_qwen4`) owns the tiled F32 prefill GEMM (`router_prefill_kernel`).
- Meanwhile, **model-specific kernels live inside shared `kernels/`** purely to access private anonymous-namespace helpers:
  - `src/kernels/gemm.hip:507-588` houses Qwen4's `hc_up_gemm_kernel` (forcing `#include "rf_qwen4_ops.h"`), and accidentally includes `"router.h"` (`gemm.hip:20`) **solely** to call `rf_routing::sigmoid(gate)` at line 583—even though `gemm.hip:15` already includes `device.h`, where `rf_device::sigmoid` lives.
  - `src/kernels/moe_q4_k.hip:285-352` houses `qwen4_gate_up` and `qwen4_down` (forcing `#include "rf_qwen4_ops.h"`), even though every Q4_K primitive they use is already exported in `src/kernels/moe_q4_k.h`.
- Because of those 3 edges (plus dead `"inkling"` permission in `ALLOWED["kernels"]`), `kernels` depends upward on `inkling`, `qwen4`, and `kernels_inkling`. Every future model that wants to fuse a custom epilogue onto a WMMA GEMM or Q4_K matvec must either pollute `kernels/` further or copy-paste the quant decoders.

### 1.2 Fragmented Kernel-Launcher Surface (6 Headers, Overlapping APIs)

Model-agnostic math is scattered across `rf_ops.h`, `rf_kernels.h`, `rf_inkling_ops.h`, `rf_qwen4_ops.h`, `rf_draft_ops.h`, and `rf_tier.h`, producing literal duplicates and near-supersets:
- **Exact duplicate:** `rf_silu_mul` (`src/kernels/draft.hip:461-468`) === `rf_qwen4_swiglu` (`src/kernels/qwen4.hip:316-322`) — identical signature and math.
- **Unnecessary splits where Qwen4 wrote a strict superset of `rf_ops.h`:**
  - `rf_qwen4_norm` vs `rf_rms_norm` (strided, multi-token, optional post-scale/gate, `n <= 8192`, plus fast wave-per-row `norm_rows_kernel`).
  - `rf_qwen4_matvec_f32` (batched 1..8) vs `rf_matvec_f32` (1 token only).
  - `rf_qwen4_mul_sigmoid` (3D strided) vs `rf_mul_sigmoid` (1D flat).
  - `rf_qwen4_to_f16` (scalar 1D) vs `rf_to_f16` (vectorized `float4 -> half4` 2D strided, awkwardly placed in `rf_kernels.h`).
  - `rf_qwen4_round_bf16` split out of `rf_round_input(enum rf_qtype, ...)` even though host `src/rf_quant.c:306` already handles `RF_BF16`.
- **Generic dense/MoE math misnamed or siloed:** `struct rf_q4_k_segment` (`src/rf_kernels.h:121`) is reused for Q6_K and BF16 GEMMs; `rf_qwen4_rope`, `rf_qwen4_top_prob`, `rf_qwen4_top_k`, `rf_qwen4_window_visible`, `rf_qwen4_route`, `rf_feature_mix`, and `rf_store_kv` are completely model-agnostic primitives living in model headers.
- **Minor kernel-header cruft:** `groups_of` (`qwen4_common.h:25`) duplicates `groups_for` (`ops_common.h:190`) in the same translation unit; `aligned16` is defined 5 times; unused `#include "weighted_sum.h"` remains in `qwen4_attention.hip:7`, `qwen4_deltanet.hip:6`, and `qwen4_hc.hip:6`.

#### Quantization Format Coverage Matrix

| Format | Dense Matvec (1..8) | Multi-Seg Dense | Dense WMMA GEMM | MoE Gate+Up Decode | MoE Gate+Up Prefill | MoE Down Decode | MoE Down Prefill | Input Round |
|---|---|---|---|---|---|---|---|---|
| **Q4_K** | `moe_q4_k.hip:127` (`R=1..2`, LDS) | Yes (≤8) | Yes (`gemm.hip:434`, ≤8 segs, `splits=1`) | Inkling SITU + Qwen4 SwiGLU | Yes (`gemm.hip:788`, SITU & SwiGLU) | Inkling + Qwen4 | Yes (`q4_k_format`, header re-unpacked 16×/blk) | `ops.hip:244` |
| **Q6_K** | `ops.hip:179` (`R=1..4`, LDS, `addrspace(1)`) | No | Yes (1 seg, `splits=1`) | No | No | `qwen4.hip:186,208` (naive 1 wave/row) | Yes (`q6_k_format`, `joined=false`) | `ops.hip:244` |
| **Q8_0** | `draft.hip:81` (`R=1\|3`) | No | **Missing** | No | No | `moe_pairs.h:119,176,299` | Yes (`q8_0_format`) | `ops.hip:274` |
| **Q5_0** | **Missing** | No | **Missing** | No | No | `moe_pairs.h:119,176,299` | Yes (`q5_0_format`) | `ops.hip:274` |
| **BF16** | `qwen4.hip:24,88` (`R=1`) | No | Yes (1 seg, `splits`, `ragged=true`) | No | No | No | No | Split (`qwen4.hip:242`) |
| **F32** | `ops.hip:24` (`T=1`) + `qwen4.hip:88` (`T=1..8`) | No | Custom LDS GEMM (`qwen4_prefill.hip:423`) | No | No | No | No | N/A |

### 1.3 Missing Reusable Host "Middle Layer"

`src/rf_forward.c` (1,610 lines), `src/rf_qwen4_forward.c` + `src/rf_qwen4_forward_dflash.c` + `src/rf_qwen4_state.c` (2,149 lines), and `src/rf_draft.c` (607 lines) all solve the exact same host problems independently:
1. **Device allocation & scratch aliasing:** Qwen4 has a clean two-pass 256B-aligned `struct carver` with static region aliasing (`rf_qwen4_state.c:25-38, 213-222`) allocated eagerly at full `PREFILL=2048` (~1.7 GiB). Inkling has 19 separate `hipMalloc`/`hipFree` calls plus a lazily-grown bump arena (`arena_for`) that reserves 4 GiB at prefill (and leaks dead per-visit outputs inside `visit_kept` across all 48 visits). DSpark has 23 separate `hipMalloc` calls.
2. **Dense linear & projection-batch dispatch:** Inkling has `struct projections` (`rf_forward.c:465-547`) that batches up to 8 same-`k` Q4_K projections into one launch and deduplicates `rf_to_f16` / `rf_round_input` for shared inputs. Qwen4 has `product()`/`gemm()` (`rf_qwen4_forward.c:82-185`) supporting BF16 + split-K, but lacks `struct projections`—so `attention_inputs` + QSA indexer convert the exact same `s->mixed` tensor to f16 up to **5 times** per attention layer during prefill.
3. **Host quantized embedding gather:** Repeated **6 times** (`rf_forward.c:1164`, `rf_draft.c:473`, `rf_qwen4_dflash_walk.c:10`, and 3 copy-pasted wrappers inside `rf_qwen4_forward.c:1029, 1058, 1087`).
4. **F32→BF16 exact shadow conversion:** Identical pack-if-exact + upload pattern duplicated in `narrow_controls` (`rf_model.c:180-242`) and `narrow_routers` (`rf_qwen4.c:300-339`).
5. **Stream error latching (`LAUNCH`), trace hooks, and feature capture:** Triplicated across Inkling, Qwen4, and DSpark; Inkling's `feature()` (`rf_forward.c:1182-1195`) and Qwen4's `rf_qwen4_dflash_feature()` (`rf_qwen4_forward_dflash.c:78-89`) are nearly identical `hipMemcpy2DAsync` loops.
6. **Two-pass GGUF model loading skeleton:** Repeated 5 times across Inkling, Qwen4, MTP, DSpark, and DFlash2 (including copy-pasted `multiplies()`, `NAME(...)` macros, and ad-hoc GGUF array/bool readers bypassing `rf_loader`).

### 1.4 Compile-Time Hardcoded Model Shapes

Every model dimension (`LAYERS`, `HIDDEN`, `HEADS`, `HEAD_DIM`, `EXPERTS`, `EXPERT_FF`, `VOCAB`, `WINDOW`) is a compile-time `enum` (`rf_model.h`, `rf_qwen4.h`, `rf_draft.h`, `rf_qwen4_dflash.h`). You cannot even run a second checkpoint size of an existing family without duplicating its files. Yet on gfx1151, **only a few inner-loop constants** (`head_dim`, `group`, `row_blocks` unroll factor, `T`) actually benefit from compile-time specialization—and those can be dispatched at the kernel launcher boundary while host structs hold runtime `struct rf_hparams` loaded from GGUF.

### 1.5 Top-Layer Coupling & Ripple Map for Model #3

Adding a 3rd model family currently touches **13+ areas**:
- **Naming asymmetry:** Inkling owns unprefixed generic names (`rf_model.[ch]`, `rf_forward.[ch]`, `rf_draft.[ch]`, `RF_HIDDEN`, `RF_LAYERS`, `RF_VOCAB`, `rf_trace_fn`), forcing a 16-file manual whitelist in `layers.py` while Qwen4 cleanly prefixes `rf_qwen4*`.
- **Chat templates:** Inkling lives inline in `src/rf_chat.c` while Qwen4 is split into `src/rf_chat_qwen4.c`. `rf_chat_qwen4_{begin,token,finish}` are leaked in public `src/rf_chat.h:139-141`. `struct rf_chat_specials` and `struct rf_chat_stream` concatenate every model's fields flatly and share an untagged `int state` with disjoint magic ranges (`0..4` vs `100..102`).
- **Server snapshot heuristic is hardcoded to ChatML:** `src/rf_server.c:492-523` (`save_points`) scans for the first and last occurrence of a single `e->reply_header` token (`<|im_start|>`). This fails for Inkling (distinct system/user/model tokens) and any non-ChatML 3rd model.
- **Tokenizer is binary-branched:** `src/rf_tokenizer.c:229-246` hardcodes `"gpt2"` and dispatches via `t->pre == RF_PRE_QWEN35 ? ... : ...` (`:838`), duplicating contraction and whitespace matchers (`contraction` vs `qwen35_contraction`, `match_at` vs `qwen35_spaces`), and rejecting `"qwen35"` despite `rf_tokenizer.h:32` documenting it.
- **Engine/drafter metadata leaks:** `src/rf_engine_model.h:21-23` holds only one static `(n_draft, p_min, n_draft_max)` triple per target model, forcing `src/rf_engine_qwen4.c:77-80` to mutate `e->o` inside `open_model()` to distinguish MTP vs DFlash2. Inkling-only `tier_top`/`tier_tail` sit in generic `rf_engine_options`, and `draft_in_step` exists only because Inkling's drafter isn't integrated into `rf_forward`.
- **Benchmarks & golden tests are Inkling-bound:** `bench/{forward,prefill,tier}.c` bypass `rf_engine` and hardcode Inkling headers/tokens; `tests/model/golden.h:19-28` mixes generic dump loading with Inkling constants and process-global singletons; `tests/CMakeLists.txt:222,228` immediately breaks on adding a 3rd model because it regex-matches the literal string `"inkling2_loop, qwen4exp"`.

### 1.6 The Top Is Testable Only With a Model on a GPU

- `rf_server.c` (1,491 lines: slots, prefix reuse, stop strings, streaming, the error paths)
  and `rf_engine.c` include no model's header and nothing of HIP. They build into `rifosh_gpu`
  all the same, because `rf_engine.c` holds the list of families.
- So the server's only test is `tests/model/test_server.py`: a model, a GPU, 56 s, label
  `slow`. `tools/mutate.py` covers 13 host files and neither of these. The MSan and TSan
  presets carry no GPU code, so neither sees the server's loop. No fuzz target takes a whole
  request.
- Half of the model contract is optional. Sequences, snapshots and clones are null in
  Inkling's table (`rf_engine_model.h`), so the server has two cache policies, and Inkling
  prefills from the start for a regenerated reply or a second conversation.
- What a family must do is written down only as Qwen4's test: `test_qwen4_spec.c` (greedy
  equals plain for every draft length, stopping and going on, sampling, the end of the
  context, snapshots, sequences, clones, a failed call). It already builds twice, once a
  drafter. Inkling's `test_spec.c` covers part of it.

### 1.7 Measuring Is by Hand

Section 3's ports are only worth what a measurement says, and the measuring has gaps:

- The machine drifts 4-9% between runs of unchanged code, against the benchmarks' 5%
  tolerance ([test overhead](2026-12-04-test-overhead.md), [audit](2026-12-06-audit.md)). The
  notes alternate the old and the new binary by hand.
- The decode budget's table is made from a `rocprofv3` trace by hand, and is from 2026-12-04
  ([progress](progress.md)).
- The plans a kernel takes for each token count came from scans made with throwaway code
  ([batch segments](2026-12-04-batch-segments.md)).
- 32 kernels spill to scratch under the system's clang 23. The Debug presets list them;
  nothing holds the count.
- No tool checks that a launcher has a GPU test of its own. The audit found seven of Qwen4's
  without one.

---

## 2. Target Architecture: Sharing Code & Performance Wins Without Losing ISA Control

### 2.1 High-Level Design

**What does not change.** A forward pass stays host code written for its model: it queues
launches on one stream, in the model's order, with the model's fusions. There is no graph, no
IR and no generic pass. A launch costs 2-7 µs on the GPU, a batch must give each token the
bits it gets alone, and a fusion is shaped by what the model computes next: a layer that hid
those would hide what the speed comes from. Sharing goes *under* the passes (device code they
are built from) and *beside* them (host code every pass needs), and the top is closed over a
contract that every family meets in full.

**Principles.**

1. In a kernel, sharing is compile-time only: header-only `inline __device__` templates and
   policy structs, so that LLVM emits the same zero-scratch ISA and `-ffp-contract=on` and the
   `sched_barrier` placements hold. No run-time dispatch in an inner loop.
2. A kernel lives with whoever launches it. What two families launch is shared; what one
   launches is that family's, built from the shared device code.
3. A move and a port are different commits. A move leaves every kernel's hash as it was
   (`tools/kernel_code.sh`). A port changes one kernel and comes with its measurement.
4. A piece is shared when it has a second user, not before. Most of 2.2 and 2.3 has two or
   three today.
5. One contract a boundary, held by a tool or a test, not by a note.

**Layers.** Each includes only what is below it, and `tools/layers.py` says so:

```text
 app        main.c: names the families, hands the list to the engine
 server     rf_server, rf_http, rf_json, rf_sample: host only, runs on any family
 engine     rf_engine (the family contract), rf_spec_run, rf_chat (an ops table a format),
            rf_tokenizer (a table of pre-tokenizers): host only
 ---------------------------------------------------------------------------- contract
 families   inkling/   qwen4/   model 3   |   toy (tests only, no GPU)
            loader and hparams, forward pass, sequences, drafters, chat ops,
            its own kernels: the fusions and what only it computes
 ---------------------------------------------------------------------------- GPU below
 exec       rf_loader, rf_carver, rf_exec, rf_linear, rf_embed_gather, rf_narrow_bf16:
            what every pass needs on the host, with no model in it
 kernels    shared launchers by weight format and plain op (rf_ops.h, rf_kernels.h)
 prim       header-only device templates: no kernel, no launcher, no model's constant
 core       bytes and pure logic: files, GGUF, quant formats, buffers, cursors
```

| Module | May include | Changes from today |
|---|---|---|
| `core` | `core` | |
| `prim` | `prim` | new; `device.h`, `ops_common.h` and the format decoders move in |
| `kernels` | `core`, `prim`, `kernels` | loses `inkling`, `qwen4` and `kernels_inkling` (1.1) |
| `kernels_<family>` | those, the family, itself | generic kernels leave for `kernels` |
| `exec` | `core`, `exec` | new, from the three passes' copies (1.3) |
| a family | `core`, `exec`, itself | Inkling's files take its name |
| `engine`, `server` | as now | move to the host-only library |
| `app` | `core`, `engine`, `server`, each family's table | the list of families moves here |

`rf_engine_open` takes the list of families in place of `rf_engine.c`'s own. Then the engine
and the server need no GPU: they join `rifosh_core`, under the sanitizers that carry no GPU
code, the fuzzers and `tools/mutate.py`.

**The family contract.** `struct rf_engine_model` with nothing optional:

| Part | Calls | Today |
|---|---|---|
| What it is | architectures, chat ops, the limits (context, batch, drafts) | limits are Inkling's constants, asserted for Qwen4 |
| Opening | reads its hparams and its drafter from the files, sets the drafting defaults | a static triple a family, patched in `open` for DFlash2 |
| Sequences | count, use, reset, clone, position | Qwen4 only |
| A pass | prompt, batch, keep; a batch gives each token the bits it gets alone | both families, as `rf_spec_model` |
| Drafting | draft; the engine runs `rf_spec_run` over the four | a `speculate` wrapper a family, and `draft_in_step` |
| Snapshots | save, restore, saved, at the offsets the chat render names | Qwen4 only, found by a scan for a ChatML token |
| Failure | a failed call ends its sequence until a reset | Qwen4's rule; Inkling's flag is the whole pass's |

Two things hold it. The **family suite**: `test_qwen4_spec.c`'s cases written against the
contract and built once a family and drafter, as it is built twice now. And the **toy
family**: a model in `tests/` whose next token is a function of those before it, as
`test_spec_run` has, with a drafter that is wrong when told to be and calls that fail when
told to. The toy passes the suite without a GPU, and it is what the server's tests, a
whole-request fuzzer and the mutation tool run on. The hooks `RIFOSH_FAIL_STEP` and
`RIFOSH_FAIL_BUFFER` become the toy's.

**Kernels in three tiers.**

- `prim/`: what a kernel is made of (reductions, format decoders, matrix-instruction blocks,
  norm, rope, convolution, the attention phases). Details in 2.2.
- Shared kernels: one launcher for each (format, op, regime) the matrix in 1.2 has, built
  from `prim/`, declared in `rf_ops.h` and `rf_kernels.h`. A cell the matrix lacks is filled
  here once, for every family.
- A family's kernels: its fusions and its own ops, from the same `prim/`. A fused kernel keeps
  its unfused twin, which traced passes run and a bit-for-bit test holds it to, as now.

Shapes are run-time values on the host (`struct rf_hparams`, read from the file). They become
compile-time where a launcher picks an instantiation: by tokens, blocks a row, head
dimension. A launcher refuses a shape it has no instantiation for, and a family lists the
shapes it needs. The plans a kernel takes for each token count stay beside the kernel, and the
benchmark that scanned them is kept, so that another compiler means a scan and not a search.

**The host building blocks** (details in 2.3) are a pass's scratch and device memory
(`rf_carver`), its stream, failure flag, trace and feature capture (`rf_exec`), its products
with their shared inputs converted once (`rf_linear`), and the two host jobs done six and two
times over (`rf_embed_gather`, `rf_narrow_bf16`). They take sizes and pointers, never a model.

**What the tools decide.**

| Rule | Held by |
|---|---|
| Which module includes which; no cycles | `tools/layers.py`, with the table above |
| A move changes no kernel | `tools/kernel_code.sh` |
| No kernel uses scratch; the system compiler's spills do not grow | `tools/no_scratch.sh`, and a baseline of the 32, as `tests/surviving_mutants.txt` is one |
| Every launcher has a GPU test of its own | a new check beside `tools/exports.py` |
| A family meets the contract | the family suite |
| The server and the engine are right without a model | their tests on the toy, fuzzed and mutated |
| A port is faster | a script that alternates the base commit's binary with the tree's; `tools/bench.sh` for the baseline |
| Where a token's time goes | a script from a `rocprofv3` trace to the budget's table |

**Adding a model, then.** A loader that fills `rf_hparams` and names its tensors. A forward
pass over `exec` and the shared kernels. Kernels for what only it computes. Its table of the
contract and its chat ops. A line where `main.c` names the families. Golden dumps, and the
family suite built for it. Nothing in the server, the engine, the tokenizer's code (a table
row at most), `layers.py` beyond its patterns, or the CLI's tests.

**Porting a win, then.** A win is a policy of a primitive (rows a wave, staged inputs, global
pointers, a wave-wide select). The kernel that has it is rebuilt from the primitive with the
same hash. The kernel that lacks it takes the policy in a commit of its own, measured against
its base, with its bit-for-bit test. If the measurement says no, the entry says so with the
numbers, and the policy stays off for that kernel: section 3 is a list of candidates, not of
gains.

**Not in this design.**

- A graph, an IR, or one pass for every model.
- Kernels that are polymorphic at run time.
- Requests batched together. A batch of 2 costs 1.34 of one token
  ([batched forward](2026-12-04-batched-forward.md)), so two conversations at once could
  nearly double the tokens. It needs kernels that take tokens of different sequences in one
  launch. The contract's `batch` is one sequence's tokens; this would be a second call, later.

**Risks.**

- The register allocator. Moving a loop into a helper has spilled kernels and changed which
  products fuse ([contraction](2026-12-04-fp-contract.md),
  [batch segments](2026-12-04-batch-segments.md), [long context](2026-12-04-long-context-attention.md#the-kernels-in-named-phases-2026-12-06)).
  Hence principle 3, and a primitive that cannot be moved with the same hash stays where it
  is.
- Instantiations. There are 267 kernels (262 and the DFlash2 drafter's 5). A policy that doubles a template's instantiations
  is paid in build time and in the scratch check's list; a family names the ones it uses.
- Building for a model that is not here. Hence principle 4. The attention templates (2.2,
  item 5) are the largest piece and the one most shaped by the next model: last.

### 2.2 Components: Shared GPU Primitives (`src/kernels/prim/`)

1. **`prim/math.h` + `prim/reduce.h`** (consolidates `device.h`, `f32_rounded.h`, `ops_common.h`, `qwen4_common.h`):
   - Single definitions of `as_global<T>()` (`__attribute__((address_space(1)))`), `groups_for` (delete `groups_of`), `aligned16`, `bf16_to_float`, `round_bf16`, `silu`, `half_at`, `half_bits_of`.
   - `pair_sum` (Knuth TwoSum), wave-first `group_reduce<Op, Waves>` (replaces 7 ad-hoc reductions), wave-first `indexed_best` and `softmax_summary` (`{max, sum, index}` — unifies `ops.hip:argmax`, `qwen4.hip:top_prob`, `draft.hip:markov_pick`, `qwen4_dflash.hip:top_k`), ballot `rank_among`, and batched 2-pass 11-bit radix threshold select (`tier.hip` + `qwen4_attention.hip`).
2. **`prim/quant_blocks.h` + `prim/wmma_blocks.h`** (extracted from `gemm.hip`, `moe_q4_k.h`, `ops.hip`):
   - Unify `gemm.hip`'s two incompatible abstractions (`*_block` for dense GEMM vs `*_format` for MoE down GEMM) so `q4_k`, `q6_k`, `q8_0`, `q5_0`, and `bf16` share one block decoder interface.
   - Immediately unlocks **Q8_0/Q5_0 dense prefill GEMM** (currently missing, blocking DSpark prefill GEMM noted in `backlog.md`) and fixes `q4_k_format::fragment_at` unpacking the 16-byte header 16× per block.
   - Move `hc_up_gemm_kernel` back into `qwen4_hc.hip` (including `wmma_blocks.h`), restoring `"kernels": {"core", "kernels"}` as 100% pure in `tools/layers.py`.
   - Rename `struct rf_q4_k_segment` to `struct rf_gemm_segment` and expose `count` (multi-segment) and `splits` (split-K) uniformly across `rf_gemm_{q4_k,q6_k,bf16}` (`gemm_kernel` already implements both).
3. **`prim/matvec.h` + `prim/moe.h` + `prim/router.h`**:
   - Share `ops.hip`'s tuned Q6_K decoder (`address_space(1)`, multi-row `R`, LDS staging) with `qwen4.hip` (replacing its naive `q6_k_lane_dot`).
   - Parameterize `moe_q4_k.h` with `Act` (`situ_act` / `swiglu_act` / `identity`) and `Picker` (`routed` / `routed_plus_shared` / `grouped`) — matching `gemm.hip:788`'s design. Specialize `row_blocks_fixed` for `{9, 8, 2, 0}` instead of only `{9, 0}`.
   - Unify router selection into `prim/router.h` with `ScorePolicy` (`sigmoid_bias` vs `softmax` using `pair_sum`) + 0-barrier wave-level `select_top`, and promote `qwen4_prefill.hip`'s 64×64×16 `router_prefill_kernel` into shared `rf_gemm_f32` (reusable by Inkling prefill routing and `control.hip`).
4. **`prim/norm.h`, `prim/rope.h`, `prim/conv1d.h`**:
   - One RMS norm template (`PerThread = 12|32`, optional weight/post/sigmoid-gate/f16-out, clamped loads) + `norm_rows_kernel` (wave-per-row for `n <= 256`, many rows), deleting 3 duplicate implementations.
   - One in-register `neox_rope_pair` + `head_norm_rope_store<HeadDim>` template (unifying `draft.hip:heads_kernel`, `qwen4_attention.hip:attention_prep_kernel`, and DFlash2 `inject`).
   - One chunked causal 1D conv template (`Taps, Dilation, StatePolicy, Epilogue`) unifying `short_conv`, `ssm_conv`, and `ple_conv`.
5. **`prim/attention_decode.h` + `prim/attention_prefill.h`**:
   - **Decode:** Unify `attention.hip` and `draft.hip`'s nearly identical 4-phase split-K engine (`key_dots` → `chunk_softmax` → `chunk_values` → `add_parts`) via compile-time policies (`HeadDim`, `Group`, `Tokens`, `Sink`, `Bias`, `Mask` [dense/window/ring/visible-list], `EarlyV`, `Combine`), and generalize `HeadDim=256 / Group=8` so Qwen4 & DFlash2 gain multi-token KV sharing and skip-combine without duplicating 700+ lines.
   - **Prefill:** Unify `flash.hip` and `qwen4_prefill.hip` into `wmma_flash_attention<HeadDim, Group, TileTokens, TileKeys, DimHalves, Policy>` with `DimHalves=1` (dim 128) and `DimHalves=2` (dim 256, LDS `S` exchange).

### 2.3 Components: Shared Host Building Blocks (`src/`)

- **`rf_carver` (with lazy growth):** Extract `struct carver` + region-aliasing from `rf_qwen4_state.c:25-38`, replace the 19 + 23 manual `hipMalloc` calls in `rf_forward.c` and `rf_draft.c`, and combine it with Inkling's lazy `BATCH` → `PREFILL` scratch growth (saves ~1.7 GiB VRAM on decode-only Qwen4 sessions and cuts Inkling's 4 GiB prefill arena by reclaiming dead visit outputs).
- **`rf_linear` (unified dispatcher + `struct rf_proj_batch`):** Merge `rf_forward.c`'s `struct projections` with `rf_qwen4_forward.c`'s `product()`/`gemm()` across `{F32, BF16, Q4_K, Q6_K, Q8_0}`. Every model gets automatic Q4_K segment batching, `to_f16` / `llama_rounding` deduplication on shared inputs, and BF16 split-K heuristics.
- **`rf_embed_gather` + `rf_narrow_bf16` + `rf_exec`:** Collapse the 6 embedding gather copies, 2 BF16 shadow-narrowers, 3 `LAUNCH` macros, 2 trace helpers, and 2 feature-capture loops into small core utilities.
- **Table-driven `rf_chat_ops` & `rf_tokenizer`:**
  - Split Inkling out of `rf_chat.c` into `rf_chat_inkling.c` behind a `struct rf_chat_ops` vtable (`render`, `load_specials`, `stream_*`); move `rf_chat_qwen4_*` out of public `rf_chat.h`; use tagged unions in `rf_chat_specials` / `rf_chat_stream`.
  - Have `rf_chat_render()` return structured segments (template markup vs untrusted text) **plus exact `head_end` and `reply_start` offsets**. This simultaneously fixes special-token prompt injection AND decouples `rf_server.c:save_points()` from ChatML.
  - Replace `rf_tokenizer.c`'s binary `RF_PRE_QWEN35` ternary with a lookup table mapping `tokenizer.ggml.pre` strings to matcher functions, deduplicating contraction/space rules, and add `tokenizer.ggml.add_bos_token` support for future models.
- **Engine, Benchmarks & Golden Tests:**
  - Let `open_model()` populate `e->draft_defaults` directly instead of a single static triple on `rf_engine_model`; support an `eos_tokens[]` list instead of a single `e->eos`; integrate drafter lifecycle with `reset()`/`prefill()`/`step()` cleanly so `draft_in_step` disappears.
  - Port `bench/forward.c` and `bench/prefill.c` to `rf_engine` and extract `bench/bench_util.{h,c}` so every new model gets real-model benchmarks automatically.
  - Make `tests/model/golden.h` instance-based and model-agnostic (move Inkling constants/slot mapping to `inkling_golden.h`), share the trace-comparison/spec-verification harnesses, and relax `tests/CMakeLists.txt:222,228` so adding a model doesn't break CLI regex tests.

---

## 3. High-Signal Unported Performance Wins

Filtered against `notes/2026-12-06-audit.md` — intentionally excluding ideas already measured and rejected on this machine (Qwen4 grouped MoE decode for 2–4 tokens, Qwen4 single-launch MoE, Inkling BF16 router, zero-copy file mappings, and pre-converting mixer outputs to f16). All impacts below are **(not measured)** until benchmarked.

Sized from the notes, where they say something (added with the amendment):

- **The first row has nothing to give.** The gather at layer 1 was moved ahead of layer 0, so
  that nothing waits for it: decode 16.81 ms a token before and after, prefill 1.5% slower,
  reverted ([Qwen4](2026-12-05-qwen4.md), "Two more from the audit"). A draft step's gather is
  16 µs a token, 0.12% ([audit](2026-12-06-audit.md#rejected-the-token-embedding-on-the-device)).
- `top_prob` is 12 µs a call since it went to 64 workgroups and a merge, 2.4 calls a round;
  `route_kernel` is 4.7 µs a call, 0.19 ms a token ([audit](2026-12-06-audit.md)). The
  wave-wide selects and the pair sums have that much to work on.
- A Qwen4 batch is 18.2 ms and ~3.9 ms a further token, the routed experts' bytes
  ([Qwen4](2026-12-05-qwen4.md), milestone 9). The dense rows' gain in a batch is inside the
  18.2.
- At depth a checked batch pays attention once a token: four kernels, 0.77 ms a token at
  25.5K ([Qwen4](2026-12-05-qwen4.md)). Keys read once a batch is worth most there.

| Optimization | Currently In | Missing In / Target | Mechanism & Notes |
|---|---|---|---|
| ~~Async H2D in `gather()`~~ (measured, see above) | Inkling (`rf_forward.c:1174`), DSpark (`rf_draft.c:481`) | **Qwen4** (`rf_qwen4_forward.c:962`) | Calls synchronous `hipMemcpy` in `embed`, `ple` (layer 1), `mtp_input`, and `dflash`, draining the GPU stream mid-forward-pass at layer 1. Use `hipMemcpyAsync` with double/pinned staging. |
| **Wave-shuffle reductions instead of 8-barrier LDS trees** | `draft.hip:592` (`wave_combine`), `router.h:204` (`select_top`) | **Qwen4 DFlash2 `top_k`** (`qwen4_dflash.hip:61-66`), `top_prob` (`qwen4.hip:449`), `argmax` (`ops.hip:584`), `route_kernel` (`qwen4.hip:296-305`) | `top_rounds` runs `k=16` × 8-step LDS trees = 128+ `__syncthreads()` per WG; `route_kernel` runs 16+ WG barriers per token where `select_top` needs 0. |
| **Replace remaining FP64 `double` reductions with `pair_sum`** | `ops_common.h:65` (measured 2.4× faster in rms_norm) | **Qwen4** `route_kernel` (`qwen4.hip:285`), `ple_gate` (`:351`), `ple_conv` (`:393`); **Inkling** `clip_row` (`inkling_common.h:29-37`) | gfx1151 has low FP64 throughput; `pair_sum` is bit-exact for ggml sums. |
| **`address_space(1)` global pointers in LDS kernels** | `ops.hip:65-76` (measured +40 GB/s at `T=2` in Q6_K) | `segments_q4_k` (`moe_q4_k.hip:175`), `moe_pairs.h`, `gemm.hip`, `qwen4_hc.hip:108`, `qwen4.hip:88` | Prevents LLVM lowering array/struct weight loads to `flat_load` (which stalls on `lgkmcnt`). Audit ISA for `flat_` on each. |
| **Hoist Q4_K block header & enable Q6_K `joined` in MoE GEMM** | `gemm.hip:q4_k_block`, `q8_0/q5_0/q4_k_format` | `gemm.hip:q4_k_format::fragment_at` (`:941-975`), `q6_k_format` (`:979`) | `q4_k_format::fragment_at` re-reads and unpacks the 16B header 16× per block; `q6_k_format` sets `joined = false` (redundant decode in both half-waves). |
| **Multi-row-per-wave (`R > 1`) & `row_blocks` unroll for Qwen4 batches** | `ops.hip` Q6_K (`R=1..4` + staging), `segments_q4_k` (`row_blocks==9`, `R=2`), `draft.hip` Q8_0 (`R=3`) | **Qwen4** `matvec_bf16_kernel` (`qwen4.hip:24`), `down_q6_k_kernel` (`:208`), `qwen4_gate_up`/`down` | At `T=4..8` (DFlash2 verify batches—34 of 42 ms in `backlog.md`), `R=1` saturates vector cache on F32 input reads, and Qwen4's `k=2048` (`8` blocks) / `ff=512` (`2` blocks) never get compile-time `#pragma unroll`. |
| **Multi-token KV sharing + skip-combine + in-register prep in Qwen4/DFlash2 attention** | Inkling `attention.hip` (`Q=3*T`, single-launch combine), `draft.hip` (`Q=3*T`, skip combine when `splits==1`, in-register `heads_kernel`) | **Qwen4** `qwen4_attention.hip:66-379` & DFlash2 `rf_qwen4_forward_dflash.c:100-195` | `qwen4_attention.hip` runs 1 token/WG (re-reading KV `T`× on verify and 8-token DFlash2 blocks), always launches `combine` even for `<= 64` keys, and round-trips Q/K through global memory twice in `attention_prep`. |
| **Fused gate + f16 output + `tile_keys=64` in prefill attention** | Inkling `flash.hip:40` | **Qwen4** `qwen4_prefill.hip:46`, `rf_qwen4_forward.c:801-835` | Qwen4 prefill attention pays 3 passes (`attention_prefill` → `mul_sigmoid` → `to_f16`) and 2 barriers per 16 keys vs Inkling's fused gate+f16 and 64-key tiles. |
| **Chunked parallel `ple_conv_kernel` & vectorized `rf_to_f16`** | `ssm_conv_kernel` (`qwen4_deltanet.hip:24`), `rf_to_f16` (`gemm.hip:1102`) | **Qwen4** `ple_conv_kernel` (`qwen4.hip:369-416`), `rf_qwen4_to_f16` (`qwen4_attention.hip:383`) | `ple_conv_kernel` walks all `tokens` serially per thread (no recurrence prevents chunking); `rf_qwen4_to_f16` is scalar 1 elem/thread. |
| **2-pass 11-bit batched radix select** | Inkling `tier.hip:298-414` | **Qwen4 QSA** `qwen4_attention.hip:507-612` | QSA does 4 unbatched 8-bit passes (+ tie pass) vs `tier.hip`'s 2 batched 11-bit passes with `[lo, hi]` range skip. |
| **Qwen4 → Inkling wins:** `norm_rows_kernel`, ring-buffered O(1) rewind, prefill router GEMM, skip final `mix_then` on non-output tokens | Qwen4 (`qwen4_common.h:154`, `rf_qwen4_forward.c:1236,1261`, `qwen4_prefill.hip:423`) | **Inkling** `ops.hip:476`, `rf_forward.c:988, 1301, 1353` | Inkling's `rf_forward_rewind` launches `rf_conv_rollback` + `hipStreamSynchronize` on every speculative rollback; `mix_then` runs over all 2048 prefill tokens even when `!features`; `rf_rms_norm` always launches 1 full WG/row. |
| **Reuse `rf_sampler` buffers & O(1) `byte_of()`** | N/A (host) | `rf_server.c:902`, `rf_vocab.c:56-72` | `rf_server.c` `malloc`/`free`s ~5–6 MB of sampler buffers on every HTTP request despite `rf_sampler` tracking `touched[]` for O(tokens) reset; `byte_of()` linearly scans 256 entries per space/newline byte. |

---

## 4. Concrete Bugs & Latent Hazards Found

*Handled 2026-12-11, each in turn: [the review's bugs](2026-12-11-review-bugs.md). The lines
marked "Handled" below say what came of each.*

1. **~260 MiB of unused `token_embd.weight` uploaded to GPU in Inkling:** `src/rf_model.c:159-164` documents `token_embd` as host-only (`rf_model.h:108`) and only reads it on CPU, but **never sets `l->host[0] = embd`**—so `rf_loader_copy` allocates and uploads ~260.5 MiB to VRAM unused. Likewise, `src/rf_draft.c:160` uploads BF16 `markov_w2` to `m->device`, quantizes it into a separate buffer, and leaves the dead BF16 copy resident forever. *Read again 2026-12-11: `rf_model.c` sets no `l->host[]`. Not measured.* *Handled: both fixed. 260,527,104 bytes measured for `token_embd` (248.5 MiB; "260" is MB); `markov_w2` 102,429,696 by the file, not measured.*
2. **Stale drafter cache desync after `rf_engine_reset` on Inkling:** `src/rf_engine_inkling.c:130-133` resets `f` but **omits `rf_draft_reset(k->d)`**. Resetting and then prefilling to the previous position makes `rf_draft_position(d) == rf_forward_position(f)`, causing `draft_in_step` and `rf_inkling_spec.c:25` to draft against stale KV caches and `f_rnn` from the prior conversation. *Read again 2026-12-11: `reset` calls only `rf_forward_reset`. Whether stale drafts follow was not run; it can cost speed only, since the model checks every draft.* *Handled: fixed; a test drafted from the stale state without it.*
3. **Special-token prompt injection in server:** `src/rf_server.c:723` renders user messages into one string and `src/rf_server.c:945-947` tokenizes the entire string with `parse_special = true`, so literal `<|im_end|>`, `<|im_start|>`, or `<|end_message|>` inside user text become live control tokens. *Read again 2026-12-11: `rf_server.c:723` passes `true`.* *Handled: fixed for chats; a chat's text is marked and never parsed for control tokens. A raw `/v1/completions` prompt still is.*
4. **Unchecked weight types / dead pass-1 check in Inkling & DSpark:**
   - `src/rf_model.c:78`: `if (w[j]->data != nullptr && w[j]->type != RF_F32)` is **dead code in pass 1** because `l->device == nullptr` before upload, so non-F32 loop controllers copy ~16 GiB before failing in pass 2.
   - `src/rf_draft.c:558-560`: unconditionally runs `rf_matvec_q6_k_tokens` on `d->target->output` without checking `out->type == RF_Q6_K`.
   - *Handled: both checked now. Neither has a test (no model file of another type).*
5. **Missing `.n_draft_max` clamp on Inkling:** `src/rf_engine_inkling.c:170-182` leaves `.n_draft_max = 0`, bypassing the clamp in `src/rf_engine.c:80-82` and failing late in `rf_spec_run` if a caller requests `n_draft > 7`. *Handled: fixed, with a test.*
6. **Forward-rewind loophole in Qwen4:** `src/rf_qwen4_forward.c:1261-1269` doesn't update `sq->last_n = keep` (unlike `rf_forward_rewind:1367`), so calling `rewind(2)` then `rewind(5)` advances `pos` *forward* from `+2` to `+5`. Also `rf_qwen4_forward_save` doesn't clear `rewindable`. *Read again 2026-12-11: the rewind checks `keep <= last_n` and never lowers it. The speculative loop rewinds once a batch, so nothing reaches it today.* *Handled: both fixed.*
7. **Contract / edge-case bugs:**
   - `src/rf_qwen4_forward.c:1311`: writes `*made = 0` before checking `made != nullptr` or `drafts != nullptr`.
   - Loaders (`rf_model.c:248`, `rf_qwen4.c:345`, `rf_qwen4_dflash.c:199`, `rf_draft.c:217`) call `snprintf(error, error_size, ...)` without guarding `error != nullptr`, violating the documented `error (if not null)` contract.
   - `rf_engine_prefill(..., n=0)` returns `true` leaving `logits`/`argmax` unwritten (`rf_engine_qwen4.c:130`, `rf_engine_inkling.c:138`).
   - `src/kernels/qwen4_hc.hip:99` casts directly to `_Float16` without `half_bits_of` (`f32_rounded`), risking `v_fma_mixlo_f16` rounding drift on ties.
   - `src/kernels/draft.hip:295` computes `expf(s - m)` with `m = -INFINITY` if an entire chunk is masked (`-inf - -inf = NaN`; compare `qwen4_prefill.hip:50`'s `no_max = -1e30f`).
   - Dead `f->zero_id` device allocation in `src/rf_forward.c:80`, non-reentrant `static char name[96]` in `src/rf_model.c:87-92`, redundant `rf_vocab_load` in `src/main.c:284`, and stale docs claiming Inkling doesn't draft while sampling (`rf_engine.h:59`, `rf_server.h:16`, `main.c:411`).
   - *Handled: fixed are the null `made`, the two loaders whose headers promise a null `error` (`rf_model.c`, `rf_qwen4.c`; the other two promise none), the empty prefill, `zero_id`, the second vocabulary and the stale docs. Not changed, with the reasons in the entry: the `qwen4_hc.hip` cast (the built kernel has no `v_fma_mix*`), `draft.hip:295` (no chunk is all masked), and the `static char name` (documented, one thread).*

---

## 5. Recommended Phased Roadmap

The first review's four phases, with the second's seams and tools put first: they are what
the later phases are checked and measured with. Each step is small enough for
`tools/check.sh`, `tools/kernel_code.sh` (the same hashes for a move) and `tools/bench.sh`.

0. **Phase 0 — Seams and tools (no kernel changes):** *Done 2026-12-11:
   [phase 0](2026-12-11-phase0-seams.md); the bugs before it, [one by one](2026-12-11-review-bugs.md).*
   - `rf_engine_open` takes the list of families; `rf_engine.c` and `rf_server.c` move to
     `rifosh_core`.
   - The toy family and the family suite (2.1). The server's tests on the toy in the quick
     gate, a fuzz target for whole requests, `rf_server.c` and `rf_engine.c` in
     `tools/mutate.py`.
   - The check that every launcher has a GPU test; the script that alternates two binaries;
     the script from a trace to the budget's table; a baseline of the system compiler's
     spills.
   - The bugs of §4, each from a test that fails first (`l->host[0] = embd`, `rf_draft_reset`,
     the rewind).
1. **Phase 1 — Boundaries and names (zero ISA change):** *Done 2026-12-11:
   [phase 1](2026-12-11-phase1-boundaries.md), but for `rf_qwen4_to_f16`, which is another
   kernel than `rf_to_f16` and goes with phase 2.*
   - Remove `#include "router.h"` from `gemm.hip`, extract `wmma_blocks.h`, move
     `hc_up_gemm_kernel` to `qwen4_hc.hip` and `qwen4_gate_up`/`down` out of `moe_q4_k.hip` (or
     generalize them), and tighten `ALLOWED["kernels"]` to `{"core", "kernels"}`.
   - Delete duplicate kernels (`rf_silu_mul`, `rf_qwen4_to_f16`, `rf_qwen4_round_bf16`) and
     consolidate generic launcher declarations into `rf_ops.h` + `rf_kernels.h`.
   - Rename Inkling's unprefixed files and constants (`rf_model` → `rf_inkling_model`, and so
     on): mechanical, the same hashes, and `layers.py` loses its list of 16 names.
2. **Phase 2 — Build `src/kernels/prim/` & harvest cross-model perf wins:**
   - *Done 2026-12-11: [the five headers](2026-12-11-phase2-prim.md).* Extract
     `prim/{math,reduce,norm,quant_blocks,wmma_blocks}.h` first (`kernel_code.sh`
     identical).
   - Port the wins from §3 one commit at a time, each measured against its base: wave-shuffle
     `top_k`/`top_prob`/`route`, `pair_sum` on `route`/`ple`/`clip`, `q4_k_format` header hoist
     + `q6_k` matvec sharing, the `address_space(1)` audit, Qwen4 `row_blocks` unroll & `R>1`
     matvecs. The attention templates last (2.1, risks).
3. **Phase 3 — Extract the host building blocks:** *Done 2026-12-11:
   [phase 3](2026-12-11-phase3-host-blocks.md): the carver, `rf_linear`, the latch, one row
   dequantizer, one device copy. Left out, with why: Qwen4's lazy scratch, one trace helper,
   Qwen4 on the projection batch.*
   - Extract `rf_carver` (with lazy prefill growth), `rf_exec` (`LAUNCH`/trace/features),
     `rf_embed_gather`, `rf_narrow_bf16`, and `rf_linear` (`struct rf_proj_batch`).
   - Migrate Inkling, Qwen4, and DSpark onto them.
4. **Phase 4 — The whole contract, and a top that knows no model:** *Done
   ([entry](2026-12-11-phase4-contract.md)) but the run-time `rf_hparams`, left for a second
   checkpoint size; `bench/{forward,prefill}.c` stay Inkling's beside a new `bench_engine`.*
   - Sequences and snapshots for Inkling (the short convolutions' histories, the window rings'
     reach of 2048 tokens, the drafter's caches and `f_rnn`: [backlog](backlog.md), Server), so
     that nothing in the family table is optional and the server has one cache policy.
   - The engine runs `rf_spec_run` over a family's four calls; `speculate` and `draft_in_step`
     go.
   - Refactor `rf_chat` to a `struct rf_chat_ops` vtable returning structured segments +
     snapshot boundaries (fixing both prompt injection and `save_points`).
   - Make `rf_tokenizer` pre-tokenizers table-driven, port `bench/{forward,prefill}.c` to
     `rf_engine`, split `tests/model/golden.{h,c}` into model-agnostic vs Inkling helpers, and
     move model dimensions from compile-time `enum`s into runtime `struct rf_hparams` (keeping
     compile-time specialization only at kernel dispatch).

---

## Open Questions

- Which model #3 (or #3/#4) is next on the horizon? Knowing whether it uses standard GQA/MLA/RoPE/SwiGLU/MoE vs exotic mixers will tell us which `prim/` templates (especially `attention_decode.h`, `attention_prefill.h`, and `moe.h`) pay back immediately.
- Should Inkling's unprefixed files (`rf_model`, `rf_forward`, `rf_draft`) be renamed to `rf_inkling_*`, or left as-is to minimize git churn? Both reviews say rename; the roadmap has it in Phase 1, where it is a pure move.
- For Qwen4 DFlash2 verify batches (`T=4..8`), how much of the 34 ms verify batch is `R=1` BF16/Q6_K matvecs + unshared-KV attention vs Q4_K MoE? Measuring that with `rocprofv3` will rank the Phase 2 kernel ports by real tok/s impact.
- ~~Does the toy family live in `tests/`, as the golden dumps' reader does, or in `src/` behind a
  build option? In `tests/` the binary cannot serve it, which is the point.~~ In `tests/toy/`;
  `rifosh_toy` is a second binary, of the tests, with the toy as its only family.
- Are requests batched together wanted (2.1, "Not in this design")? If so, the contract's
  `batch` should be written with a second call in mind.
- ~~How much of the family suite can Inkling pass before Phase 4? Its sequences and snapshots
  are the cases it would skip.~~ 6 of 11 cases have something to check on Inkling; the 5
  others are sequences, snapshots, clones and a pass made to fail
  ([phase 0](2026-12-11-phase0-seams.md#3-the-family-suite)).

# Phase 1: boundaries and names (2026-12-11)

The [architecture review](2026-12-11-architecture-review.md)'s phase 1: moves and renames, no
kernel's code changed. Branch `phase1-boundaries`, on `bb7f114`. Release preset, ROCm's
compiler, 2026-12-11. One section a step, each its own commit.

## How "no kernel changed" is shown

`tools/kernel_code.sh` on the release build's kernel objects, before the first change and
after each step, compared by kernel name (a kernel may change file), and by hash alone
where names changed (section 5). The tool had to change first: its hash took in the address of each instruction, which the disassembler writes into
the line's comment, so every kernel after a moved one got a new hash. It took in the zeroes
between two functions too ("..."), which a kernel now last in its file does not have. Both
are left out now. With that, `sum_splits_kernel` before and after a kernel above it left the
file: the same 212 lines.

## 1. The shared kernels know no model

`gemm.hip` included `rf_qwen4_ops.h` and Inkling's `router.h`, `moe_q4_k.hip`
`rf_qwen4_ops.h`: the shared kernel files held three of Qwen4's kernels, and one of them took
its sigmoid from Inkling's router (it is `rf_device::sigmoid`, by another name).

- `kernels/wmma_blocks.h` (new): what the kernels on the matrix instruction share, out of
  `gemm.hip`: the workgroup's shape, `x_prefetch`, `q4_k_block`, `q6_k_block`, `bf16_block`,
  the B fragments, `dense_groups`, `aligned16` and `aligned8`. In an anonymous namespace, as
  `ops_common.h` is.
- `kernels/qwen4_hc_gemm.hip` (new): `hc_up_gemm_kernel` and `rf_qwen4_hc_up_gemm`, out of
  `gemm.hip`.
- `kernels/qwen4_moe.hip` (new): `qwen4_gate_up`, `qwen4_down` and their launchers, out of
  `moe_q4_k.hip`. They were moved, not made general: nothing of Inkling's would launch them.
  `device_wave_size` went to `moe_q4_k.h` for the two files that ask it.
- `tools/layers.py`: `ALLOWED["kernels"]` is `{"core", "kernels"}`. No exception.
- `tests/system_compiler_spills.txt`: the two lines of `qwen4_gate_up` and `qwen4_down` name
  their new file.

**Measured:** 267 kernels before and after, the same code kernel by kernel
(`tools/kernel_code.sh`). `tools/layers.py`: 105 files, 12 modules, no violations.
`tools/check.sh` (commit): passes, 398 s, 58 tests.

**Dead end:** `device_wave_size` as an `inline` function of `device.h` gave an external
symbol that `tools/exports.py` refused (used by one file of `src/` only, as it counts).

## 2. The plain operations are shared, and two duplicates go

`ops.hip` was in Inkling's module, though it holds every launcher of `rf_ops.h`.

- `kernels/inkling_ops.hip` (new): Inkling's part of it, with the launchers of
  `rf_inkling_ops.h` (the clip, the short convolution and its rollback, the key and value
  store, the router and the expert groups). `ops.hip` keeps the rest and is a shared file;
  `matvec_f32_row` went from `router.h` to `device.h` for it. 267 kernels, the same code.
- `rf_silu_mul` (the drafter's) and `rf_qwen4_swiglu` were one kernel twice: the same 67
  lines of instructions (disassembled, the names apart). `rf_silu_mul` is in `rf_ops.h` and
  `ops.hip` now, for both; `rf_qwen4_swiglu` is gone.
- `rf_qwen4_round_bf16` is `rf_round_input` with `RF_BF16` now: the kernel moved to `ops.hip`
  as it was, `round_bf16` to `ops_common.h`.

**Measured:** 266 kernels, each with the code it had (`swiglu_kernel` is the one gone).
`test_qwen4_ops` (40 tests), `test_draft_ops` (8) and `test_ops` (16) pass.
`tools/check.sh` (commit): passes, 366 s; the models' golden tests among its 36 release tests.

**Not done here:** `rf_qwen4_to_f16`. It is not `rf_to_f16` twice: that one converts four
values a thread and asks for aligned rows of a multiple of 4. Putting it in Qwen4's decode
changes what runs there, so it goes with the ports of phase 2, with its measurement.

## 3. A shared launcher is declared and built in shared files

Two launchers that are no one model's were still in a model's files.

- `rf_moe_group` was declared in `rf_kernels.h` and built in Inkling's `inkling_ops.hip`. Its
  kernel is in `moe_legacy.hip` now, beside the grouped products that read its result, and
  `group_picks` went from `router.h` to `moe_groups.h`.
- `rf_matvec_q8_0_tokens` (a dense product by weight format) was the drafter's. It is declared
  in `rf_ops.h` and built in `ops.hip`, beside the Q6_K one.

**Measured:** 266 kernels; 264 with the code they had. `argmax_chunk_kernel` and
`argmax_final_kernel` differ in one instruction each of 257 and 212 lines: the distance
from the instruction to `argmax_partial`, the library's buffer, which grew by the Q8_0
kernels now lying between (0xcf90 -> 0x13960, 0xce98 -> 0x13868). `tools/kernel_code.sh`
cannot tell that from a change; the two were read line by line.
`tools/check.sh` (commit): passes, 409 s.

**Not done:** Qwen4's launchers that only its own code calls and that are general by what
they compute (`rf_qwen4_rope`, `rf_qwen4_top_k`, `rf_qwen4_top_prob`, `rf_qwen4_route`,
`rf_qwen4_window_visible`), and the drafter's `rf_feature_mix`. A second model calling one
is the reason to move it; phase 2 ports three of them and moves them then.

## 4. Inkling's files carry its name

Qwen4's files were all `rf_qwen4*` and `kernels/qwen4*`; Inkling's had the plain names, and
`tools/layers.py` listed them, 16 names in two lists.

| Was | Is |
|---|---|
| `rf_model.[ch]` | `rf_inkling_model.[ch]` |
| `rf_forward.[ch]` | `rf_inkling_forward.[ch]` |
| `rf_draft.[ch]`, `rf_draft_ops.h` | `rf_inkling_draft.[ch]`, `rf_inkling_draft_ops.h` |
| `rf_tier.h` | `rf_inkling_tier.h` |
| `kernels/{attention,control,draft,flash,mix,moe_decode,tier}.hip` | `kernels/inkling_<the same>.hip` |
| `kernels/router.h` | `kernels/inkling_router.h` |

The includes, the header guards, the build files and `tests/system_compiler_spills.txt`
follow. `tools/layers.py`: Inkling is `rf_inkling*` and `kernels/inkling*`, one pattern each.
The notes before this one keep the old names.

**Measured:** the 266 kernels of step 3, each the same (`tools/kernel_code.sh`, by kernel
name). `tools/check.sh` (commit): passes, 408 s. It notes five kernels near spilling as
new: their file's name is, their register counts are what they were.

## 5. Inkling's types, functions and constants carry its name

What Inkling's headers declared under plain names, as if the engine had one model:

- `rf_model*` -> `rf_inkling_model*`, `rf_forward*` -> `rf_inkling_forward*`, `rf_draft*` ->
  `rf_inkling_draft*` (types and functions, the drafter's two launchers among them),
  `struct rf_layer` -> `struct rf_inkling_layer`, `rf_trace_fn` -> `rf_inkling_trace_fn`.
- The 55 constants of its headers: `RF_HIDDEN` -> `RF_INKLING_HIDDEN`, and so each of
  `RF_LAYERS`, `RF_VOCAB`, `RF_DRAFT_*`, `RF_TIER_*`, `RF_MIX_*`, `RF_ATTENTION_*`,
  `RF_CTRL_*` and the rest. None was defined elsewhere too, and no new name was taken.

By a script over the tracked sources, tools, README and `LEARNINGS.md` (whole identifiers
only): 1669 replacements in 44 files, then the formatter.

`tools/kernel_code.sh` changed once more for it: a branch's line named its target as the
kernel's name and an offset, and six kernels' names hold a type that was renamed. The name
is left out of what is hashed.

**Measured:** 266 kernels before and after, the same 266 hashes; 6 kernels have a new name.
`tools/check.sh` (commit): passes, 471 s; 68 release tests, the sanitizer builds 46, 32 and 32.
The rename touched most tests, so the gate ran them all.

**Not done:** Inkling's launchers and their argument types (`rf_mix`, `rf_attention`,
`rf_clip`, `rf_router`, `rf_tier_*`, `rf_markov_*` and the others of `rf_inkling_ops.h`,
`rf_inkling_tier.h` and `rf_inkling_draft_ops.h`, about 30). Their header says whose they
are, and phase 2 moves the general ones among them to shared code under shared names.

## Open questions and next steps

- `rf_qwen4_to_f16` against `rf_to_f16`, measured (section 2): phase 2.
- The launchers that are general by what they compute but one model's by use (section 3),
  and Inkling's launchers' names (section 5): with phase 2's `prim/`.
- `tools/kernel_code.sh` cannot tell a kernel's distance to a device global from a change
  (section 3). Two kernels have one. If more come, the tool needs the relocations.

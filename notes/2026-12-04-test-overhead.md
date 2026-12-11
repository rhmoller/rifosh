# 2026-12-04 — Test overhead: the gate takes ~40% of session time

Branch `expert-matvec`, after the [DSpark drafter entry](2026-12-04-dspark-drafter.md). Progress
felt slow, so this entry measures how much time goes to `tools/check.sh` and what makes it slow.
It is an analysis only: nothing was changed and no tests were run for it.

## Method

- **Session history.** The Claude Code transcript of the session that ran from Dec 3, 20:50 to
  Dec 4, 11:18 (UTC). Each Bash call was paired with its result to get its duration. Background
  runs were timed from their launch to their completion notification. Active time counts every
  gap between transcript events shorter than 11 minutes: **8.1 h**. That leaves out a 12-minute
  pause and the night.
- **Gate logs** the session left in its scratchpad (`gate*.out`, `check*.log`, `timing.out`).
  The per-test table below comes from CTest's `Test #n: … sec` lines in `gate3.out`, the last
  complete run (started 09:48).
- **Compiler flags.** Read from `build/<preset>/CMakeCache.txt`. The device flags come from a
  dry run (`clang++ -###`) of the asan preset's HIP compiler, given the same flags.

## How much time goes to the gate

| | Time |
|---|---|
| Full-gate runs (`tools/check.sh`), plus one timing run and one partial gate | ~17 runs, **~3.4 h of wall clock, ~42% of active time** |
| Time the agent spent blocked in the foreground (waiting on a gate or on its own wait loops) | **~2 h** |
| Last 2.6 h (08:40 → 11:18) | **~66%** spent inside a gate |
| Gate runs that failed or were aborted | 7 of 17 |

The gate has grown quickly: under a minute on the evening of Dec 3, then 5–8 min overnight,
12 min at 08:40, **40.6 min** at 09:48. The run started at 11:08 was still in the asan step 10
minutes later, when the session ended. The long-context attention work is still uncommitted
because it is waiting on that gate.

**Every failed or aborted run failed on a check that takes seconds:**

| Run started | What failed |
|---|---|
| 23:53 | gcc `-Werror=bad-function-cast` in `rf_test.h`, gcc `-fanalyzer` leak in `test_ops.c` |
| 00:01 | cppcheck only, found after 7.9 min |
| 06:45 | format-check, clang-tidy |
| 09:09 | gcc and tidy build errors; stopped after 15.5 min |
| 09:39 | `no_scratch` under the asan preset's compiler (system clang 23 spills where ROCm's doesn't) |
| 10:57 | format-check, which failed 2 min in; stopped after 10 min |
| 11:08 | unfinished when the session ended |

They were found 5–40 minutes into a run, because `check.sh` doesn't stop at a failure and runs
the slow test steps before cppcheck.

## Where the 40 minutes go

From gate3, which passed:

| test | asan | tidy | coverage | release | gcc | total |
|---|---|---|---|---|---|---|
| test_spec | 448 s | 445 s | 452 s | 8.5 s | 8.5 s | 1362 s |
| test_forward_batch | 185 s | 184 s | 184 s | 4.1 s | 4.2 s | 562 s |
| test_golden_moe_gpu | 43 s | 84 s | 85 s | 13 s | 19 s | 245 s |
| **all tests in the preset** | 709 s | 767 s | 766 s | 37 s | 43 s | **2357 s** |

msan (10 s), tsan (25 s) and the fuzz corpus replay (30 s) make up the rest.

- **Two tests account for 82% of all test time.** Tests take up about 98% of the gate's
  40.6 min; builds, static analysis and fuzzing are minor.
- **They are ~50× slower in the three Debug presets.** `CMAKE_HIP_FLAGS_DEBUG` is just `-g -g`,
  and the driver dry run shows no `-O` flag reaching the device compile. So asan, tidy and
  coverage test GPU kernels built at -O0. That code isn't what ships, and it can't be sanitized
  anyway: gfx1151 has no device-side ASan.
  - The same tests take 445 s in tidy (host at -O0, no sanitizer) and 448 s in asan (host at -O1
    with ASan + UBSan). That points at the device code rather than ASan (guess, not tested by
    changing the flag).
  - `test_spec` at 448 s is close to the model tier's 600 s `TIMEOUT`. Adding a few more model
    tests will start producing timeouts.
- **The same GPU and model tests run in five presets.** The tidy preset exists for static
  analysis, but its test run duplicates asan without the sanitizers. Coverage then runs the whole
  suite a third time at -O0.
- **Everything runs one after another.** The test presets set no `jobs`, so CTest runs one test
  at a time, and every preset waits for the previous one. msan, tsan and fuzz are host-only
  builds (`RIFOSH_HIP=OFF`), so a kernel change cannot affect them, yet they run on every gate.

## Process effects that multiply the cost

1. **The gate blocks all other work.** Its last step is the benchmark, so the agent kept the GPU
   idle for the whole run ("I'm keeping the GPU idle so its bench step stays clean"). It also
   builds from the working tree, so the agent left the tree untouched and wrote changes as
   patches in the scratchpad.
2. **Full gates for small changes.** Examples: "Document the CLI and run the full gate" (468 s)
   and "Update notes, then run the full gate".
3. **A bug in the agent's wait loops.** `until ! pgrep -f 'tools/check.sh'` matches its own
   command line, so it never exits. Four of these loops each hit the 10-minute timeout between
   09:48 and 10:28, while no one was at the keyboard, and the agent did very little in that time.

## Recommendations, highest value first

1. **Build device code at -O2 in the Debug presets.** Add `-O2` to the HIP Debug flags for asan,
   tidy and coverage, scoped to device code with `-Xarch_device -O2` so host code stays
   unoptimised for the sanitizers. Estimate (not measured): the three ~12-minute steps drop to
   about 1–2 minutes each, and the gate goes from ~40 to ~8–10 minutes.
2. **Run cheap checks first and stop at the first failure.** Order: format-check, cppcheck, then
   build every preset (which covers gcc `-Werror`/analyzer and tidy), then `no_scratch`, then
   tests. Keep a `--keep-going` flag for full runs. This would have caught all 7 failures above in
   under a minute.
3. **Stop running tests in tidy, and run coverage only on milestones.** Tidy's value is in
   compiling, and coverage only measures host code.
4. **Split the suite into tiers.**
   - **quick** (<1 min, while iterating): format, cppcheck, incremental release build,
     `ctest -LE slow` or a name filter, `no_scratch`.
   - **commit** (~3–5 min after fix 1, estimate): build every preset, run the asan and release
     suites in full, and run msan/tsan/fuzz-corpus only when the change touches them.
   - **full** (merging to main or overnight): today's `check.sh`, including coverage, timed
     fuzzing and the benchmark.
5. **Choose steps from the changed files** (a `check.sh --changed` mode based on
   `git diff --name-only`):

   | Files changed | What to run |
   |---|---|
   | `*.md`, `notes/` | nothing |
   | `src/kernels/*.hip` | asan and release with `-L gpu` and `-L model`, plus `no_scratch`; skip msan, tsan and fuzz |
   | `src/rf_gguf.c`, `rf_cursor.c`, `rf_tensor_file.c` | add the fuzz preset |
   | `bench/` | the benchmark only |
   | `tests/<x>` | that test executable, plus static analysis |

   A cheap general version: after the build, run only the test binaries Ninja relinked (newer
   than a stamp file), plus the model tier.
6. **Add a `slow` label** to `test_spec`, `test_forward_batch` and `test_golden_moe_gpu`. **Add
   `RESOURCE_LOCK gpu`** to the GPU tests so CTest can run the CPU tests in parallel with `-j`.
   msan and tsan could also run alongside the GPU presets.
7. **Take the benchmark out of the gate, and run the gate on a snapshot.** Running it in a
   `git worktree` at the commit (or `git stash create`) lets editing continue during a gate. With
   the benchmark moved out, the GPU is free for experiments.
8. **Fix how the agent waits.** It should rely on the background-task notification (or
   `Monitor`) instead of `pgrep` loops; that can go in a project CLAUDE.md note.

Fixes 1–3 are small CMake and `check.sh` edits and should remove most of the overhead on their
own. Tiers and change-based selection (4–5) keep it low as the model tests grow.

## What was done (branch `test-tiers`)

Recommendations 1–7 are implemented. Recommendation 8 (how the agent waits) is a working habit,
not code. Changes:

- `CMakeLists.txt`: `-Xarch_device -O3` for HIP in Debug builds, the level release uses. A
  driver dry run confirms that the host compile still gets no `-O`.
- `tests/CMakeLists.txt`: label `slow` on the three slow tests, and `RESOURCE_LOCK gpu` on
  every `gpu` test. `CMakePresets.json`: CTest runs 8 tests at a time.
- `tools/check.sh`: tiers `quick`, `commit` and `full` (the default). Cheap checks come first,
  the gate stops at the first failure (`--keep-going` turns that off), and the time of each step
  is printed. The tidy preset is built but its tests are not run. Coverage, gcc's tests, timed
  fuzzing and the benchmark are in `full` only. `--changed` selects tests through
  `tools/changed_tests.py`, and `--snapshot` runs the gate in a separate worktree.

Measured in `~/code/rifosh-tests` with the GPU to itself, 2026-12-04 ~12:40–12:55 UTC+1:

| | before (gate3) | after |
|---|---|---|
| asan tests | 709 s | **56 s** |
| `test_spec`, asan | 448 s | 9.2 s |
| `test_forward_batch`, asan | 185 s | 4.7 s |
| `test_golden_moe_gpu`, asan | 43 s | 37 s (host-side CPU reference work, guess) |
| coverage step | 766 s | 101 s |
| `check.sh quick` | — | 14 s (fresh snapshot tree, build included) |
| `check.sh commit` | — | **155 s** |
| `check.sh full` | 40.6 min | **336 s** |
| `check.sh commit --changed`, nothing changed | — | 6 s |

The release, asan and gcc test steps are now each about as long as their GPU tests, which run
one at a time under the `gpu` lock.

What `--changed` selected (commit tier):

| Edit (`touch`) | Tests run |
|---|---|
| `README.md` | none |
| `tests/gpu/test_ops.c` | `test_ops` in release and asan |
| `src/kernels/ops.hip` | every `gpu` test, `kernels.no_scratch`, `cli.*` in release and asan; nothing in msan, tsan or fuzz |
| `src/rf_gguf.c` | everything that links `rifosh_core`, in every preset; not the sanitizer canaries |

A test that skips (exit 77, `status="notrun"` in CTest's JUnit output) is not recorded as
passed, so it is selected again next time.

The `full` run failed one step: the benchmark comparison, with `ops.control` −5.2% and `ops.mix`
−5.9%. The release build is untouched by these changes. An unmodified build of `4e7d4d6`, run
back to back with this branch, gave the same numbers (control ~1750 µs against the baseline's
1655, mix ~630 against 592). So it was the machine's state at the time, not the code. A browser
tab held ~30% CPU throughout.

## Open questions and next steps

- Merge `test-tiers` into `expert-matvec` when the other session is between commits. The first
  gate after the merge rebuilds the HIP code of asan, tidy and coverage once.
- `test_golden_moe_gpu` (37 s in asan) is now the longest test. Profile where its time goes
  before shortening it.
- `ops.control` and `ops.mix` were ~6% off the baseline on an unmodified build. Find out whether
  that is background load or a baseline recorded in a lucky state, and whether a 5% tolerance
  suits these two short kernels.
- Can the device code be compiled once and shared between the presets? Every GPU preset
  compiles the kernels itself, and the release and gcc presets both use ROCm's clang.
- Does the `no_scratch` difference between system clang and ROCm clang mean the gate should
  check both compilers for scratch, as it now does by accident through the asan preset?

*Since:* the tiers are merged. The scratch check reads each preset's own kernels, so it sees
every compiler the build uses
([audit](2026-12-06-audit.md#finding-5-the-scratch-check-read-other-kernels-than-the-builds)). The other three
are open ([backlog](backlog.md)).

## The commit tier again (2026-12-06)

The Qwen4 model tests took `check.sh commit` from 155 s to 731 s: release's tests 277 s (114 of
them test_forward_long), asan's 353 s (347 of them the model tests: test_qwen4_qsa alone 121
s), msan's and tsan's 40 s, the fuzz corpus 28 s. The model tests' host code is little and
already runs under asan in test_forward_batch and test_spec's small cases; what they check is
the GPU's numbers, which release checks. So commit now runs release without the label long
(test_forward_long) and the sanitizers without the label model; full runs everything. Commit:
**264 s** (release 163, asan 25, msan 10, tsan 11, fuzz corpus 28, tidy's build 25).

## The rules (2026-12-06)

- `tools/check.sh` (now the commit tier by default) before each commit: the changed tests only
  (`--changed` is its default, `--all` runs every one). Seconds when no test's inputs changed,
  ~5 minutes at most.
- A merge to main needs the commit gate's pass on the branch head and nothing more.
- `tools/check.sh full` at most once a week, or when asked for. It took 20 minutes and more,
  and holds the GPU, so a running server has to stop. It is never a condition for committing
  or merging.

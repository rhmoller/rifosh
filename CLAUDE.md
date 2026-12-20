# Working on rifosh

What a tool can decide, a tool decides: `tools/check.sh` (the gate, README "The gate") runs the
formatter, cppcheck, the module boundaries (`tools/layers.py`), unused exports
(`tools/exports.py`), launchers' tests (`tools/launchers.py`), every compiler and sanitizer,
clang-tidy and the tests. Believe it over this file. What follows is only what no tool here
can check.

## Before a commit

- `tools/check.sh` (the commit tier) has passed on the state the work ends in. It runs once
  for a piece of work, not once a commit: the work is written whole first, then the gate
  runs, then what it reports is fixed. A failing step is fixed, never skipped or silenced.
  `full` only when asked.
- Work that changes only docs/, notes/, a top-level `*.md` or LICENSE needs no run: the gate
  says so itself and stops. The commit says the gate was not run.
- The gate never runs while something is being measured: its builds and GPU tests share the
  GPU and the memory bus with the benchmark, and skew it. Measure first, then run the gate.
- The work is then committed in chunks a reader can follow, on its branch, without asking
  first and without a gate run each. Only the last commit is the gated state, and it says
  so. A merge to `main` is still asked for.
- A new exception in `tools/layers.py` (`EXCEPTIONS`), `tools/exports.py` (`KEPT`) or
  `tests/surviving_mutants.txt` needs a reason a reviewer would accept, written beside it.
  Changing the code so that the check passes is the first choice.
- A tolerance is never loosened, nor a golden comparison skipped, to make a test pass. If the
  numbers moved for a reason, the notes say which and by how much.

## Numbers

- A claim about speed or bytes comes with its measurement: the command, the preset, the
  date. "(guess)" marks anything not measured.
- A change meant to leave the kernels' code alone (a move, a rename, a header split) is shown
  to: `tools/kernel_code.sh` hashes before the work and after it, identical.
- A change meant to be faster is measured with `tools/bench.sh`. `bench/baseline.json` moves
  only in the commit whose change moved it, on purpose.

## Tests, by kind of code

- Bytes from outside (a file, a socket): a fuzz target and its corpus (README "Fuzzing").
- A GPU kernel: a test in `tests/gpu/` against a CPU reference, on awkward sizes.
- A model's numbers: the golden dumps from llama.cpp (README "Golden references").
- Something with an inverse or a simple model (parse and write, encode and decode, a cursor):
  an `RF_PROPERTY` (README "Writing tests").
- `tools/mutate.py` runs only when asked for: a file's mutants take minutes, the server's
  twenty. Then a survivor is a missing test, or a change that changes nothing (then it goes
  in `tests/surviving_mutants.txt` with why).

## Writing

- Each piece of work gets a dated entry in `notes/` (notes/README.md says how: what was
  measured and how, the dead ends with their numbers, open questions). `notes/progress.md`
  changes in the same commit. What is settled goes to `notes/LEARNINGS.md`.
- Commit subject `Area: what changed, in plain words`; the body says why and what was
  measured. Comments, notes and messages in short plain sentences, as the existing ones are.
- Code that is no one model's stays free of every model (`tools/layers.py` checks the includes;
  names and comments are on you). A model is added as README "Models" says.

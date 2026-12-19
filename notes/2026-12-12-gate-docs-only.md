# The gate stops when only docs changed (2026-12-12)

`tools/check.sh` ran its builds, clang-tidy and static checks in full whatever had changed:
`--changed` skips only the tests whose inputs did not change. A change to the explainers in
docs/ started minutes of builds and GPU tests that could not find anything.

Now the quick and commit tiers stop at once, with a line saying why, when the tree has
uncommitted changes and every one of them is under docs/ or notes/, a top-level `*.md`, or
LICENSE. A rename counts with both its names. A clean tree is checked as before, and `full`
always runs.

None of those paths is an input to a check: tests and tools name README and notes/ only in
comments and messages (grep of tests/, tools/, fuzz/, bench/ and CMakeLists.txt).

Tested in a scratch worktree, 2026-12-12: SKIP for a docs edit, a new note, CLAUDE.md and
LICENSE together, a rename within docs/; RUNS for a clean tree, README with a src/ change,
an untracked src/foo.md, a rename from docs/ to src/ and from src/ to docs/, and `full` with
only a docs edit.

CLAUDE.md says the same, and that the gate does not run while something is being measured.

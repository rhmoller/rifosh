#!/usr/bin/env bash
# The full local gate: formatting, every build flavour with its tests (GPU tests included),
# static analysis, a short fuzz run per target, coverage, and the benchmark comparison. Runs
# every step even after a failure and exits non-zero if any step failed.
#
#   tools/check.sh
#
#   RIFOSH_FUZZ_SECONDS=120   fuzz each target for longer (default 10)
#   RIFOSH_GOLDEN_DIR=DIR     golden dump for the model tier (default
#                             ~/models/inkling2/golden/q4km-cpu-france when it exists;
#                             without one the model tests report "Not Run")
#   RIFOSH_SKIP_BENCH=1       leave out the benchmark comparison (e.g. on a busy machine)

set -uo pipefail
cd "$(dirname "$0")/.."

fuzz_seconds=${RIFOSH_FUZZ_SECONDS:-10}
default_golden=$HOME/models/inkling2/golden/q4km-cpu-france
if [[ -z ${RIFOSH_GOLDEN_DIR:-} && -d $default_golden ]]; then
    export RIFOSH_GOLDEN_DIR=$default_golden
fi

results=()
failed=0

step() {
    local name=$1
    shift
    printf '\n\033[1m==> %s\033[0m\n' "$name"
    if "$@"; then
        results+=("ok    $name")
    else
        results+=("FAIL  $name")
        failed=1
    fi
}

step "configure" cmake --preset asan
step "format-check" cmake --build --preset asan --target format-check

for preset in asan msan tsan release gcc tidy; do
    step "$preset: build + test" cmake --workflow --preset "$preset"
done

step "cppcheck" cmake --build --preset asan --target cppcheck

step "fuzz: build + corpus" cmake --workflow --preset fuzz
for source in fuzz/fuzz_*.c; do
    target=${source#fuzz/fuzz_}
    target=${target%.c}
    step "fuzz: $target for ${fuzz_seconds}s" tools/fuzz.sh "$target" "$fuzz_seconds"
done

step "coverage" tools/coverage.sh

if [[ -z ${RIFOSH_SKIP_BENCH:-} ]]; then
    step "bench vs baseline" tools/bench.sh
fi

printf '\n\033[1mSummary\033[0m\n'
printf '  %s\n' "${results[@]}"
if [[ -z ${RIFOSH_GOLDEN_DIR:-} ]]; then
    printf '  (model tests did not run: no golden dump; see tools/golden.sh)\n'
fi
exit "$failed"

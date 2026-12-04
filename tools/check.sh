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
#   RIFOSH_MODEL=FILE         the stock model for the model tier (default LM Studio's
#                             Inkling-2-Mini-Q4_K_M.gguf when it exists)
#   RIFOSH_DRAFT=FILE         the DSpark drafter for the speculative tests (default
#                             ~/models/inkling2/dspark/dspark-Inkling-2-Mini-Q8_0.gguf)
#   RIFOSH_SKIP_BENCH=1       leave out the benchmark comparison (e.g. on a busy machine)

set -uo pipefail
cd "$(dirname "$0")/.."

fuzz_seconds=${RIFOSH_FUZZ_SECONDS:-10}
default_golden=$HOME/models/inkling2/golden/q4km-cpu-france
if [[ -z ${RIFOSH_GOLDEN_DIR:-} && -d $default_golden ]]; then
    export RIFOSH_GOLDEN_DIR=$default_golden
fi
default_model=$HOME/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf
if [[ -z ${RIFOSH_MODEL:-} && -f $default_model ]]; then
    export RIFOSH_MODEL=$default_model
fi
default_draft=$HOME/models/inkling2/dspark/dspark-Inkling-2-Mini-Q8_0.gguf
if [[ -z ${RIFOSH_DRAFT:-} && -f $default_draft ]]; then
    export RIFOSH_DRAFT=$default_draft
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
if [[ -z ${RIFOSH_GOLDEN_DIR:-} || -z ${RIFOSH_MODEL:-} || -z ${RIFOSH_DRAFT:-} ]]; then
    printf '  (some model tests did not run: set RIFOSH_GOLDEN_DIR, RIFOSH_MODEL and RIFOSH_DRAFT)\n'
fi
exit "$failed"

#!/usr/bin/env bash
# The local gate, in three tiers. Cheap checks come first, and the gate stops at the first
# failure unless --keep-going is given.
#
#   tools/check.sh [quick|commit|full] [--changed|--all] [--keep-going] [--snapshot]
#
#   quick     format check, cppcheck, the module boundaries (tools/layers.py), the release
#             build, its unused exports (tools/exports.py), its launchers' tests
#             (tools/launchers.py) and its tests without the slow ones. For iterating: about
#             a minute.
#   commit    (the default) format check, cppcheck and the module boundaries. Then every
#             preset is built, which includes gcc's -fanalyzer and clang-tidy, and release's
#             unused exports and launchers' tests are checked. Then release's tests but the
#             long one
#             (label long: test_forward_long), asan's, msan's and tsan's but the model tests
#             (label model: they run in release, and under a sanitizer took 6 of the gate's 12
#             minutes), and the fuzz corpus replay; of those, only the tests whose inputs
#             changed (--changed is its default). Before each commit, and all a merge to main
#             needs: seconds when no test's inputs changed, ~5 minutes at most.
#   full      every preset's every test, plus gcc's tests, a short fuzz run per target, the
#             coverage report, the mutants that survive the tests against their baseline
#             (tools/mutate.py) and the benchmark comparison: 20 minutes and more, the model's
#             tests holding the GPU (stop a running server first). At most once a week, or
#             when asked for; never a condition for committing or merging.
#
#   quick and commit do nothing when every uncommitted change is to docs/, notes/, a
#   top-level *.md file or LICENSE: none of those is an input to any check.
#   --changed     run only the tests whose inputs changed since they last passed in that
#                 preset (tools/changed_tests.py). Builds and static checks still run in full.
#                 The commit tier's default.
#   --all         run every test of the tier, also in commit: after changing what --changed
#                 does not see (the environment's models, tests/data).
#   --keep-going  run every step even after a failure, then report them all.
#   --snapshot    run the gate in a separate worktree (RIFOSH_GATE_TREE, default
#                 ../<repo>-gate) holding the current tree, including uncommitted and
#                 untracked files. Editing can go on meanwhile. Its build directories persist,
#                 so later snapshots build incrementally.
#
#   RIFOSH_FUZZ_SECONDS=120   fuzz each target for longer (default 10)
#   RIFOSH_GOLDEN_DIR=DIR     golden dump for the model tier (default
#                             ~/models/inkling2/golden/q4km-cpu-france when it exists;
#                             without one the model tests report "Not Run")
#   RIFOSH_GOLDEN_LONG_DIR=DIR  the long dumps, prompt/ and decode/, for test_forward_long
#                             (default ~/models/inkling2/golden/long when it exists; see
#                             notes/2026-12-04-long-golden.md for how to write them)
#   RIFOSH_MODEL=FILE         the stock model for the model tier (default LM Studio's
#                             Inkling-2-Mini-Q4_K_M.gguf when it exists)
#   RIFOSH_DRAFT=FILE         the DSpark drafter for the speculative tests (default
#                             ~/models/inkling2/dspark/dspark-Inkling-2-Mini-Q8_0.gguf)
#   RIFOSH_QWEN4=FILE         Qwen4 for its model tests, and RIFOSH_QWEN4_MTP=FILE its drafter
#                             (defaults Qwen4-35B-A3B-Q4_K_M.gguf and mtp-Qwen4-35B-A3B-
#                             Q4_K_M.gguf in ~/models/qwen4-35b-a3b, when they exist)
#   RIFOSH_QWEN4_DFLASH=FILE and RIFOSH_QWEN4_DFLASH_GOLDEN_DIR=DIR
#                             Qwen4's DFlash2 drafter and its golden dump (defaults
#                             Qwen4-35B-A3B-DFlash2-BF16.gguf and golden/cpu-dflash2 there)
#   RIFOSH_QWEN4_GOLDEN_DIR=DIR, RIFOSH_QWEN4_QSA_GOLDEN_DIR=DIR and
#   RIFOSH_QWEN4_MTP_GOLDEN_DIR=DIR
#                             Qwen4's golden dumps: a short prompt, a long one and the
#                             drafter's (defaults cpu-france, cpu-qsa and cpu-mtp in
#                             ~/models/qwen4-35b-a3b/golden, when they exist; the README says
#                             how to write them)
#   RIFOSH_NEMOCHONK=FILE and RIFOSH_NEMOCHONK_GOLDEN_DIR=DIR
#                             NemoChonk Nano for its model tests, the two files of
#                             NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE merged into one, and its
#                             golden dump (defaults the merged .gguf and golden/cpu-france in
#                             ~/models/nemochonk, when they exist)
#   RIFOSH_NEMOCHONK_MTP=FILE and RIFOSH_NEMOCHONK_MTP_GOLDEN_DIR=DIR
#                             its MTP drafter (convert_hf_to_gguf.py --mtp, notes/2026-12-18-
#                             nemochonk-drafter.md) and its dump (tools/golden.sh --mtp; defaults
#                             mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf and golden/cpu-france-mtp)
#   RIFOSH_SKIP_BENCH=1       leave out the benchmark comparison (e.g. on a busy machine)

set -uo pipefail
cd "$(dirname "$0")/.."
# $EPOCHREALTIME uses the locale's decimal separator; the arithmetic below needs a point.
export LC_NUMERIC=C

tier=commit
changed=-1 # unset: the tier's default
keep_going=0
snapshot=0
for arg in "$@"; do
    case $arg in
    quick | commit | full) tier=$arg ;;
    --changed) changed=1 ;;
    --all) changed=0 ;;
    --keep-going) keep_going=1 ;;
    --snapshot) snapshot=1 ;;
    *)
        sed -n '2,/^$/s/^# \{0,1\}//p' "$0" >&2
        exit 2
        ;;
    esac
done

if ((changed < 0)); then
    changed=$([[ $tier == commit ]] && echo 1 || echo 0)
fi

# A path no check, build or test reads: the docs, the notebook, the top-level Markdown files
# and the license.
not_checked() {
    case $1 in
    docs/* | notes/* | LICENSE) return 0 ;;
    */*) return 1 ;;
    *.md) return 0 ;;
    esac
    return 1
}

# True when the tree has changes and all of them are paths no check reads (a rename counts
# with both its names). A clean tree is checked as it is.
only_unchecked_changes() {
    local entry n=0
    while IFS= read -r -d '' entry; do
        not_checked "${entry:3}" || return 1
        if [[ ${entry:0:1} == [RC] ]]; then
            IFS= read -r -d '' entry
            not_checked "$entry" || return 1
        fi
        n=$((n + 1))
    done < <(git status --porcelain=v1 -z --untracked-files=all)
    ((n > 0))
}

if [[ $tier != full ]] && only_unchecked_changes; then
    echo "Nothing the gate checks changed (only docs/, notes/, top-level *.md or LICENSE): no run."
    exit 0
fi

if ((snapshot)); then
    repo=$PWD
    gate=${RIFOSH_GATE_TREE:-$(dirname "$repo")/$(basename "$repo")-gate}
    # A commit of the working tree as it is, untracked files included, without touching
    # this tree's index or stash.
    index=$(mktemp)
    cp "$(git rev-parse --git-path index)" "$index"
    GIT_INDEX_FILE=$index git add -A
    commit=$(git commit-tree "$(GIT_INDEX_FILE=$index git write-tree)" -p HEAD \
        -m "tools/check.sh snapshot")
    rm -f "$index"
    if [[ ! -e $gate ]]; then
        git worktree add --detach "$gate" "$commit" >/dev/null || exit 1
    fi
    # Only changed files are rewritten, so the gate tree's builds stay incremental.
    git -C "$gate" checkout --quiet --detach --force "$commit" || exit 1
    git -C "$gate" clean -fdq
    echo "Gate tree: $gate at snapshot $(git rev-parse --short "$commit") of $repo"
    args=()
    for arg in "$@"; do [[ $arg == --snapshot ]] || args+=("$arg"); done
    exec "$gate/tools/check.sh" "${args[@]}"
fi

fuzz_seconds=${RIFOSH_FUZZ_SECONDS:-10}

# The models and golden dumps the model tests read, where this machine keeps them: a variable
# that is not set takes its default if that exists. One left unset is named in the summary,
# as its tests report "Not Run".
model_variables=()
model_default() { # VARIABLE -f|-d PATH
    model_variables+=("$1")
    if [[ -z ${!1:-} ]] && test "$2" "$3"; then
        export "$1=$3"
    fi
}
inkling=$HOME/models/inkling2
qwen4=$HOME/models/qwen4-35b-a3b
nemochonk=$HOME/models/nemochonk
model_default RIFOSH_GOLDEN_DIR -d "$inkling/golden/q4km-cpu-france"
model_default RIFOSH_GOLDEN_LONG_DIR -d "$inkling/golden/long"
model_default RIFOSH_MODEL -f \
    "$HOME/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/Inkling-2-Mini-Q4_K_M.gguf"
model_default RIFOSH_DRAFT -f "$inkling/dspark/dspark-Inkling-2-Mini-Q8_0.gguf"
model_default RIFOSH_INKLING_MMPROJ -f \
    "$HOME/.lmstudio/models/lmstudio-community/Inkling-2-Mini-GGUF/mmproj-Inkling-2-Mini-BF16.gguf"
model_default RIFOSH_INKLING_VISION_EXACT_DIR -d "$inkling/golden/cpu-vision-exact"
model_default RIFOSH_INKLING_VISION_RESIZE_DIR -d "$inkling/golden/cpu-vision-resize"
model_default RIFOSH_QWEN4 -f "$qwen4/Qwen4-35B-A3B-Q4_K_M.gguf"
model_default RIFOSH_QWEN4_MTP -f "$qwen4/mtp-Qwen4-35B-A3B-Q4_K_M.gguf"
model_default RIFOSH_QWEN4_GOLDEN_DIR -d "$qwen4/golden/cpu-france"
model_default RIFOSH_QWEN4_QSA_GOLDEN_DIR -d "$qwen4/golden/cpu-qsa"
model_default RIFOSH_QWEN4_MTP_GOLDEN_DIR -d "$qwen4/golden/cpu-mtp"
model_default RIFOSH_QWEN4_DFLASH -f "$qwen4/Qwen4-35B-A3B-DFlash2-BF16.gguf"
model_default RIFOSH_QWEN4_DFLASH_GOLDEN_DIR -d "$qwen4/golden/cpu-dflash2"
model_default RIFOSH_NEMOCHONK -f "$nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf"
model_default RIFOSH_NEMOCHONK_GOLDEN_DIR -d "$nemochonk/golden/cpu-france"
model_default RIFOSH_NEMOCHONK_MTP -f "$nemochonk/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
model_default RIFOSH_NEMOCHONK_MTP_GOLDEN_DIR -d "$nemochonk/golden/cpu-france-mtp"
model_default RIFOSH_NEMOCHONK_MMPROJ -f \
    "$nemochonk/mmproj/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"
model_default RIFOSH_NEMOCHONK_VISION_EXACT_DIR -d "$nemochonk/golden/cpu-vision-exact"
model_default RIFOSH_NEMOCHONK_VISION_RESIZE_DIR -d "$nemochonk/golden/cpu-vision-resize"

results=()
failed=0
started=$EPOCHREALTIME
# kernels near the register limit (tools/no_scratch.sh), as the last release run left them
registers=build/release/kernel-registers.txt
registers_before=$(cat "$registers" 2>/dev/null)

# The summary's note on those kernels: how many, and which are new since the last run that
# checked the kernels.
registers_note() {
    [[ -s $registers ]] || return 0
    printf '  note: %s kernels at 230 or more of 256 VGPRs, near spilling (%s)\n' \
        "$(wc -l <"$registers")" "$registers"
    local line
    while read -r line; do
        local vgprs=${line%% *} kernel=${line#* }
        if ! cut -d' ' -f2- <<<"$registers_before" | grep -qxF "$kernel"; then
            printf '        new: %s (%s VGPRs)\n' "$kernel" "$vgprs"
        fi
    done <"$registers"
}

summary() {
    printf '\n\033[1mSummary (%s%s)\033[0m\n' "$tier" "$( ((changed)) && echo ", changed tests only")"
    printf '  %s\n' "${results[@]}"
    local variable missing=()
    for variable in "${model_variables[@]}"; do
        [[ -n ${!variable:-} ]] || missing+=("$variable")
    done
    if ((${#missing[@]} > 0)); then
        printf '  (some model tests did not run: not set, and not where its default is: %s)\n' \
            "${missing[*]}"
    fi
    registers_note
    printf '  %s s in all\n' "$(seconds_since "$started")"
}

seconds_since() {
    python3 -c "print(f'{$EPOCHREALTIME - $1:.0f}')"
}

step() {
    local name=$1
    shift
    printf '\n\033[1m==> %s\033[0m\n' "$name"
    local t0=$EPOCHREALTIME
    "$@"
    local rc=$?
    local secs
    secs=$(seconds_since "$t0")
    if ((rc == 0)); then
        results+=("ok    $name (${secs} s)")
    else
        results+=("FAIL  $name (${secs} s)")
        failed=1
        if ((!keep_going)); then
            summary
            printf '\nStopped at the first failure (--keep-going runs every step).\n'
            exit 1
        fi
    fi
}

declare -A built_at

build() {
    local preset=$1
    cmake --preset "$preset" >/dev/null && cmake --build --preset "$preset" || return 1
    built_at[$preset]=$EPOCHREALTIME
}

# run_tests <preset> [ctest args]: the preset's tests, or with --changed only those whose inputs
# changed since they passed. Tests that pass are recorded either way.
run_tests() {
    local preset=$1
    shift
    local state=build/$preset/changed-tests.json junit=build/$preset/check-junit.xml
    local select=()
    if ((changed)); then
        local regex
        regex=$(tools/changed_tests.py select "$preset" "$state") || return 1
        if [[ -z $regex ]]; then
            echo "No test's inputs changed since it last passed."
            return 0
        fi
        # the tier's labels may leave out every changed test (test_forward_long never passes in
        # commit, which leaves it out): nothing to run is a pass then
        select=(-R "$regex" --no-tests=ignore)
    fi
    rm -f "$junit"
    ctest --preset "$preset" --output-junit "$PWD/$junit" "${select[@]}" "$@"
    local rc=$?
    tools/changed_tests.py record "$state" "$junit" "${built_at[$preset]:-0}"
    return $rc
}

# 1. Seconds: formatting, cppcheck and which file of src/ may include which.
step "configure" cmake --preset asan
step "format-check" cmake --build --preset asan --target format-check
step "cppcheck" cmake --build --preset asan --target cppcheck
step "layers" tools/layers.py

# 2. Builds: compile errors, warnings, gcc -fanalyzer and clang-tidy, before any test.
if [[ $tier == quick ]]; then
    presets=(release)
else
    presets=(release asan msan tsan gcc tidy fuzz)
fi
for preset in "${presets[@]}"; do
    step "$preset: build" build "$preset"
    if [[ $preset == release ]]; then
        step "release: exports" tools/exports.py build/release
        step "release: launchers" tools/launchers.py build/release
    fi
done

# 3. Tests, fastest feedback first. tidy's build is its check: its tests would repeat asan's.
if [[ $tier == quick ]]; then
    step "release: test (not slow)" run_tests release -LE slow
elif [[ $tier == commit ]]; then
    step "release: test (not long)" run_tests release -LE long
    step "asan: test (not model)" run_tests asan -LE model
    step "msan: test (not model)" run_tests msan -LE model
    step "tsan: test (not model)" run_tests tsan -LE model
    step "fuzz: corpus" run_tests fuzz
else
    step "release: test" run_tests release
    step "asan: test" run_tests asan
    step "msan: test" run_tests msan
    step "tsan: test" run_tests tsan
    step "fuzz: corpus" run_tests fuzz
fi

# 4. The full gate only.
if [[ $tier == full ]]; then
    step "gcc: test" run_tests gcc
    for source in fuzz/fuzz_*.c; do
        target=${source#fuzz/fuzz_}
        target=${target%.c}
        step "fuzz: $target for ${fuzz_seconds}s" tools/fuzz.sh "$target" "$fuzz_seconds"
    done
    step "coverage" tools/coverage.sh
    step "mutants" tools/mutate.py --baseline
    if [[ -z ${RIFOSH_SKIP_BENCH:-} ]]; then
        step "bench vs baseline" tools/bench.sh
    fi
fi

summary
exit "$failed"

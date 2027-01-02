#!/usr/bin/env bash
# The local gate, in three tiers. Cheap checks come first, builds and CPU/GPU tracks
# overlap, and tests are selected by semantic content hash (tools/changed_tests.py).
#
#   tools/check.sh [quick|commit|full] [--changed|--all] [--keep-going] [--snapshot] [--plan]
#
#   quick     format check, cppcheck, module boundaries (tools/layers.py), release build,
#             unused exports (tools/exports.py), launchers' tests (tools/launchers.py), and
#             release tests without the slow ones.
#   commit    (the default) parallel static checks (format-check, layers, cppcheck), then
#             fast release build + exports + launchers + non-model release tests (fail-fast
#             in seconds), then all remaining builds (gcc -fanalyzer and tidy/tidy-hip first,
#             then asan, msan, tsan, fuzz) so compiler/static-analysis issues fail in seconds
#             before touching large GGUFs. Once every build is green, two concurrent tracks:
#               - CPU track: parallel asan/msan/tsan/fuzz CPU tests.
#               - GPU track: changed release model tests clustered by model family
#                 (cpu-model -> inkling -> qwen4 -> nemochonk -> muse) so each 15-55 GB GGUF
#                 stays hot in page cache, recording passes after each family batch.
#             Finally asan's non-model GPU unit tests once the GPU is free.
#   full      every preset's every test, plus gcc's tests, a short fuzz run per target,
#             coverage, mutants (tools/mutate.py) and benchmark comparison.
#
#   --changed     run only tests whose semantic input hash changed since they last passed
#                 (tools/changed_tests.py). Default in commit.
#   --all         run every test of the tier, also in commit.
#   --keep-going  run every step even after a failure, then report them all.
#   --snapshot    run the gate in a separate worktree (RIFOSH_GATE_TREE, default
#                 ../<repo>-gate) holding the current tree, including uncommitted files.
#   --plan        show which tests would run and why without building or running tests.

set -uo pipefail
cd "$(dirname "$0")/.."
# $EPOCHREALTIME uses the locale's decimal separator; the arithmetic below needs a point.
export LC_NUMERIC=C

tier=commit
changed=-1 # unset: the tier's default
keep_going=0
snapshot=0
plan_only=0
for arg in "$@"; do
    case $arg in
    quick | commit | full) tier=$arg ;;
    --changed) changed=1 ;;
    --all) changed=0 ;;
    --keep-going) keep_going=1 ;;
    --snapshot) snapshot=1 ;;
    --plan) plan_only=1 ;;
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

if [[ $tier != full ]] && (( !plan_only )) && only_unchecked_changes; then
    echo "Nothing the gate checks changed (only docs/, notes/, top-level *.md or LICENSE): no run."
    exit 0
fi

if ((snapshot)); then
    repo=$PWD
    gate=${RIFOSH_GATE_TREE:-$(dirname "$repo")/$(basename "$repo")-gate}
    index=$(mktemp)
    cp "$(git rev-parse --git-path index)" "$index"
    GIT_INDEX_FILE=$index git add -A
    commit=$(git commit-tree "$(GIT_INDEX_FILE=$index git write-tree)" -p HEAD \
        -m "tools/check.sh snapshot")
    rm -f "$index"
    if [[ ! -e $gate ]]; then
        git worktree add --detach "$gate" "$commit" >/dev/null || exit 1
    fi
    git -C "$gate" checkout --quiet --detach --force "$commit" || exit 1
    git -C "$gate" clean -fdq
    echo "Gate tree: $gate at snapshot $(git rev-parse --short "$commit") of $repo"
    args=()
    for arg in "$@"; do [[ $arg == --snapshot ]] || args+=("$arg"); done
    exec "$gate/tools/check.sh" "${args[@]}"
fi

fuzz_seconds=${RIFOSH_FUZZ_SECONDS:-10}

# The models and golden dumps the model tests read, where this machine keeps them.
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
muse=$HOME/models/muse-glimmer-1.5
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
model_default RIFOSH_QWEN4_MMPROJ -f "$qwen4/mmproj/mmproj-Qwen4-35B-A3B-BF16.gguf"
model_default RIFOSH_QWEN4_VISION_EXACT_DIR -d "$qwen4/golden/cpu-vision-exact"
model_default RIFOSH_QWEN4_VISION_RESIZE_DIR -d "$qwen4/golden/cpu-vision-resize"
model_default RIFOSH_NEMOCHONK -f "$nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4_MOE.gguf"
model_default RIFOSH_NEMOCHONK_GOLDEN_DIR -d "$nemochonk/golden/cpu-france"
model_default RIFOSH_NEMOCHONK_DSA_GOLDEN_DIR -d "$nemochonk/golden/cpu-dsa"
model_default RIFOSH_NEMOCHONK_MTP -f "$nemochonk/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"
model_default RIFOSH_NEMOCHONK_DFLASH -d "$nemochonk/dflash2-code"
model_default RIFOSH_NEMOCHONK_MTP_GOLDEN_DIR -d "$nemochonk/golden/cpu-france-mtp"
model_default RIFOSH_NEMOCHONK_MMPROJ -f \
    "$nemochonk/mmproj/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf"
model_default RIFOSH_NEMOCHONK_VISION_EXACT_DIR -d "$nemochonk/golden/cpu-vision-exact"
model_default RIFOSH_NEMOCHONK_VISION_RESIZE_DIR -d "$nemochonk/golden/cpu-vision-resize"
model_default RIFOSH_MUSE -f "$muse/Muse-Glimmer-1.5-30B-NVFP4.gguf"
model_default RIFOSH_MUSE_DFLASH -f "$muse/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf"
model_default RIFOSH_MUSE_MMPROJ -f "$muse/mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"
model_default RIFOSH_MUSE_GOLDEN_DIR -d "$muse/golden/cpu"
model_default RIFOSH_MUSE_SWA_GOLDEN_DIR -d "$muse/golden/cpu-swa"
model_default RIFOSH_MUSE_VISION_GOLDEN_DIR -d "$muse/golden/cpu-vision-exact"

if ((plan_only)); then
    for p in release asan msan tsan fuzz; do
        if [[ -f build/$p/build.ninja ]]; then
            excl=""
            [[ $p == release ]] && excl=long
            [[ $p == asan || $p == msan || $p == tsan ]] && excl=model
            if [[ -n $excl ]]; then
                tools/changed_tests.py explain "$p" "build/$p/changed-tests.json" --exclude-label "$excl"
            else
                tools/changed_tests.py explain "$p" "build/$p/changed-tests.json"
            fi
        fi
    done
    exit 0
fi

tmp_dir=$(mktemp -d)
bg_pids=()
cleanup() {
    local pid
    for pid in "${bg_pids[@]:-}"; do
        if [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null; then
            # Kill the whole background job's process tree (e.g. ctest -> rifosh).
            pkill -TERM -P "$pid" 2>/dev/null || true
            kill -TERM "$pid" 2>/dev/null || true
        fi
    done
    rm -rf "$tmp_dir"
}
trap cleanup EXIT INT TERM

results=()
failed=0
started=$EPOCHREALTIME
registers=build/release/kernel-registers.txt
registers_before=$(cat "$registers" 2>/dev/null || true)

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

seconds_since() {
    python3 -c "print(f'{$EPOCHREALTIME - $1:.0f}')"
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

abort_bg() {
    local pid
    for pid in "${bg_pids[@]:-}"; do
        if [[ -n $pid ]] && kill -0 "$pid" 2>/dev/null; then
            pkill -TERM -P "$pid" 2>/dev/null || true
            kill -TERM "$pid" 2>/dev/null || true
            wait "$pid" 2>/dev/null || true
        fi
    done
    bg_pids=()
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
            abort_bg
            summary
            printf '\nStopped at the first failure (--keep-going runs every step).\n'
            exit 1
        fi
    fi
    return "$rc"
}

# Run several named commands concurrently; record each step's result and print logs cleanly.
# Args: pairs of ("name" "bash command string")
parallel_steps() {
    local names=() cmds=() pids=() logs=() t0s=() rc_files=()
    while (($# >= 2)); do
        names+=("$1")
        cmds+=("$2")
        shift 2
    done
    local i
    for ((i = 0; i < ${#names[@]}; i++)); do
        local log="$tmp_dir/par_${i}_$RANDOM.log"
        local rcf="$tmp_dir/par_${i}_$RANDOM.rc"
        logs+=("$log")
        rc_files+=("$rcf")
        t0s+=("$EPOCHREALTIME")
        (
            t_start=$EPOCHREALTIME
            eval "${cmds[$i]}" >"$log" 2>&1
            rc=$?
            printf '%d %s\n' "$rc" "$(python3 -c "print(f'{$EPOCHREALTIME - $t_start:.0f}')")" >"$rcf"
        ) &
        pids+=($!)
    done
    local any_fail=0
    for ((i = 0; i < ${#names[@]}; i++)); do
        wait "${pids[$i]}" 2>/dev/null || true
        local rc=1 secs=0
        if [[ -f ${rc_files[$i]} ]]; then
            read -r rc secs <"${rc_files[$i]}"
        fi
        printf '\n\033[1m==> %s\033[0m\n' "${names[$i]}"
        cat "${logs[$i]}"
        if ((rc == 0)); then
            results+=("ok    ${names[$i]} (${secs} s)")
        else
            results+=("FAIL  ${names[$i]} (${secs} s)")
            failed=1
            any_fail=1
        fi
    done
    if ((any_fail && !keep_going)); then
        abort_bg
        summary
        printf '\nStopped at the first failure (--keep-going runs every step).\n'
        exit 1
    fi
    return "$any_fail"
}

ensure_configured() {
    local preset=$1
    if [[ ! -f build/$preset/build.ninja ]]; then
        cmake --preset "$preset" -DRIFOSH_WERROR=ON >/dev/null
    fi
}

build() {
    local preset=$1
    ensure_configured "$preset" || return 1
    cmake --build --preset "$preset"
}

# run_tests <preset> [ctest args]: supports optional -L <label> and -LE <exclude> which are
# forwarded to both changed_tests.py and ctest so unchanged tests are skipped by content hash.
run_tests() {
    local preset=$1
    shift
    local state=build/$preset/changed-tests.json
    local junit="$tmp_dir/junit_${preset}_$RANDOM.xml"
    local inc_label="" exc_label=""
    local ctest_args=("$@")
    local i=0
    while ((i < ${#ctest_args[@]})); do
        if [[ ${ctest_args[$i]} == -L && $((i + 1)) -lt ${#ctest_args[@]} ]]; then
            inc_label=${ctest_args[$((i + 1))]}
            i=$((i + 2))
        elif [[ ${ctest_args[$i]} == -LE && $((i + 1)) -lt ${#ctest_args[@]} ]]; then
            exc_label=${ctest_args[$((i + 1))]}
            i=$((i + 2))
        else
            i=$((i + 1))
        fi
    done
    local select=()
    if ((changed)); then
        local sel_opts=()
        [[ -n $inc_label ]] && sel_opts+=(--label "$inc_label")
        [[ -n $exc_label ]] && sel_opts+=(--exclude-label "$exc_label")
        local regex
        regex=$(tools/changed_tests.py select "$preset" "$state" "${sel_opts[@]}") || return 1
        if [[ -z $regex ]]; then
            echo "No test's content changed since it last passed."
            return 0
        fi
        select=(-R "$regex" --no-tests=ignore)
    fi
    rm -f "$junit"
    ctest --preset "$preset" --output-junit "$junit" "${select[@]}" "${ctest_args[@]}"
    local rc=$?
    tools/changed_tests.py record "$state" "$junit"
    rm -f "$junit"
    return $rc
}

# Run release model tests in family-clustered batches (hot page cache + per-batch recording).
run_release_model_batches() {
    local exclude_long=()
    [[ $tier == commit ]] && exclude_long=(-LE long)
    local overall=0
    # 1. CPU-only model tests (tokenizers, CPU golden)
    echo "--- model batch: cpu ---"
    if ! run_tests release -L model -LE "gpu|long"; then
        overall=1
        ((!keep_going)) && return 1
    fi
    # 2-4. GPU model families back-to-back so each 18-55 GB GGUF loads once from SSD
    local fam
    for fam in family_inkling family_qwen4 family_nemochonk family_muse; do
        echo "--- model batch: ${fam#family_} ---"
        if ! run_tests release -L "$fam" "${exclude_long[@]}"; then
            overall=1
            ((!keep_going)) && return 1
        fi
    done
    return "$overall"
}

# 1. Instant static checks in parallel (~1-2 s). format-check and cppcheck share one Ninja
# invocation so they run side by side without racing on build/asan/.ninja_log.
ensure_configured asan || exit 1
parallel_steps \
    "format-check + cppcheck" "cmake --build --preset asan --target format-check cppcheck" \
    "layers" "tools/layers.py"

# 2. Fast release feedback: build, exports+launchers in parallel, then fast tests first.
step "release: build" build release
parallel_steps \
    "release: exports" "tools/exports.py build/release" \
    "release: launchers" "tools/launchers.py build/release"

if [[ $tier == quick ]]; then
    step "release: test (not slow)" run_tests release -LE slow
    summary
    exit "$failed"
fi

if [[ $tier == commit ]]; then
    # Fail fast on CPU unit tests, toy server, kernels.no_scratch, and fast GPU kernel tests.
    step "release: test (fast, not model)" run_tests release -LE model

    # Finish every compiler/analyzer/tidy build BEFORE launching heavy GPU model tests so a
    # gcc -fanalyzer or clang-tidy/tidy-hip error fails in seconds without wasting minutes on
    # GGUF loads or invalidating model ELF hashes on a follow-up refactor.
    # Run the two analyzer builds side by side first, then the four sanitizer/fuzz builds.
    parallel_steps \
        "gcc: build" "build gcc" \
        "tidy: build" "build tidy"
    parallel_steps \
        "asan: build" "build asan" \
        "msan: build" "build msan" \
        "tsan: build" "build tsan" \
        "fuzz: build" "build fuzz"

    # Launch clustered GPU model tests in the background while CPU sanitizer/fuzz tests run!
    gpu_log="$tmp_dir/gpu_model.log"
    gpu_rcf="$tmp_dir/gpu_model.rc"
    printf '\n\033[1m==> release: model tests (started in background alongside CPU tests)\033[0m\n'
    (
        t_gpu=$EPOCHREALTIME
        run_release_model_batches >"$gpu_log" 2>&1
        rc=$?
        printf '%d %s\n' "$rc" "$(python3 -c "print(f'{$EPOCHREALTIME - $t_gpu:.0f}')")" >"$gpu_rcf"
    ) &
    gpu_pid=$!
    bg_pids+=("$gpu_pid")

    # Parallel CPU test suites (overlapping 4x test_server_toy.connections + GPU model track!)
    parallel_steps \
        "asan: test (cpu)" "run_tests asan -LE 'model|gpu'" \
        "msan: test (not model)" "run_tests msan -LE model" \
        "tsan: test (not model)" "run_tests tsan -LE model" \
        "fuzz: corpus" "run_tests fuzz"

    # Wait for the GPU model track to finish and report its log cleanly.
    wait "$gpu_pid" 2>/dev/null || true
    bg_pids=()
    gpu_rc=1
    gpu_secs=0
    if [[ -f $gpu_rcf ]]; then
        read -r gpu_rc gpu_secs <"$gpu_rcf"
    fi
    printf '\n\033[1m==> release: test (model, clustered by family)\033[0m\n'
    cat "$gpu_log"
    if ((gpu_rc == 0)); then
        results+=("ok    release: test (model) (${gpu_secs} s, overlapped)")
    else
        results+=("FAIL  release: test (model) (${gpu_secs} s, overlapped)")
        failed=1
        if ((!keep_going)); then
            summary
            printf '\nStopped at the first failure (--keep-going runs every step).\n'
            exit 1
        fi
    fi

    # GPU is now free: run ASan's fast non-model GPU kernel unit tests (~1-2 s).
    step "asan: test (gpu, not model)" run_tests asan -L gpu -LE model

    summary
    exit "$failed"
fi

# 3. Full tier: every preset, every test, fuzzing, coverage, mutants, bench.
parallel_steps \
    "gcc: build" "build gcc" \
    "tidy: build" "build tidy"
parallel_steps \
    "asan: build" "build asan" \
    "msan: build" "build msan" \
    "tsan: build" "build tsan" \
    "fuzz: build" "build fuzz"
step "release: test (not model)" run_tests release -LE model
step "release: test (model)" run_release_model_batches
step "release: test (long)" run_tests release -L long
step "asan: test" run_tests asan
parallel_steps \
    "msan: test" "run_tests msan" \
    "tsan: test" "run_tests tsan" \
    "fuzz: corpus" "run_tests fuzz"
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

summary
exit "$failed"

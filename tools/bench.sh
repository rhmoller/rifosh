#!/usr/bin/env bash
# Run every benchmark in the release preset and compare with bench/baseline.json.
#
#   tools/bench.sh             fail if any metric regressed beyond the baseline's tolerance
#   tools/bench.sh --update    record the current results as the new baseline
#
# The baseline belongs to this one machine. Run on a quiet system: other GPU work, or a
# desktop compositor under load, shows up as a regression.

set -euo pipefail
cd "$(dirname "$0")/.."

update=()
case ${1:-} in
"") ;;
--update) update=(--update) ;;
*)
    echo "usage: tools/bench.sh [--update]" >&2
    exit 2
    ;;
esac

cmake --preset release >/dev/null
cmake --build --preset release

results=build/release/bench-results.jsonl
: >"$results"
while read -r binary; do
    [[ -n $binary ]] || continue
    echo "==> $(basename "$binary")" >&2
    status=0
    "$binary" --json >>"$results" || status=$?
    if [[ $status -eq 77 ]]; then
        echo "tools/bench.sh: $(basename "$binary") skipped (no GPU); not comparing" >&2
        exit 77
    elif [[ $status -ne 0 ]]; then
        echo "tools/bench.sh: $(basename "$binary") failed with status $status" >&2
        exit 1
    fi
done <build/release/bench-binaries.txt

echo >&2
exec python3 tools/bench_compare.py bench/baseline.json "$results" "${update[@]}"

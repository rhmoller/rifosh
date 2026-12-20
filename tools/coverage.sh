#!/usr/bin/env bash
# Build with llvm-cov instrumentation, run the tests, and report coverage of src/.
#
#   tools/coverage.sh            print the summary and write build/coverage/html/
#   tools/coverage.sh 90         also fail if line coverage is below 90%

set -euo pipefail
cd "$(dirname "$0")/.."

minimum=${1:-}
build=build/coverage

rm -rf "$build/profraw"
cmake --workflow --preset coverage

llvm-profdata merge -sparse "$build"/profraw/*.profraw -o "$build/coverage.profdata"

mapfile -t binaries <"$build/coverage-binaries.txt"
objects=("${binaries[0]}")
for binary in "${binaries[@]:1}"; do
    objects+=(-object "$binary")
done

common=(-instr-profile="$build/coverage.profdata" -ignore-filename-regex='/(tests|fuzz|third_party)/')

echo
llvm-cov report "${objects[@]}" "${common[@]}"
llvm-cov show "${objects[@]}" "${common[@]}" \
    -format=html -output-dir="$build/html" -show-branches=count >/dev/null
echo
echo "HTML report: $PWD/$build/html/index.html"

if [[ -n $minimum ]]; then
    lines=$(llvm-cov export "${objects[@]}" "${common[@]}" -summary-only |
        jq '.data[0].totals.lines.percent')
    if ! jq -en --argjson lines "$lines" --argjson minimum "$minimum" '$lines >= $minimum' \
        >/dev/null; then
        echo "tools/coverage.sh: line coverage $lines% is below the minimum $minimum%" >&2
        exit 1
    fi
    echo "Line coverage $lines% meets the minimum $minimum%"
fi

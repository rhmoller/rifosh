#!/usr/bin/env bash
# Fuzz one target with libFuzzer under AddressSanitizer and UBSan.
#
#   tools/fuzz.sh <target> [seconds]      e.g. tools/fuzz.sh cursor 300
#
# Seeds come from fuzz/corpus/<target>/ and are never modified. New inputs go to
# build/fuzz/corpus/<target>/, and a crashing input is written to
# build/fuzz/artifacts/<target>/. Copy a crasher into fuzz/corpus/<target>/ once it is
# fixed, so every build replays it from then on.

set -euo pipefail
cd "$(dirname "$0")/.."

target=${1:?usage: tools/fuzz.sh <target> [seconds]}
seconds=${2:-60}

if [[ ! -f fuzz/fuzz_$target.c ]]; then
    echo "tools/fuzz.sh: no fuzz target '$target' (expected fuzz/fuzz_$target.c)" >&2
    exit 2
fi

cmake --preset fuzz >/dev/null
cmake --build --preset fuzz --target "fuzz_$target"

seeds=fuzz/corpus/$target
work=build/fuzz/corpus/$target
artifacts=build/fuzz/artifacts/$target
mkdir -p "$seeds" "$work" "$artifacts"

exec "build/fuzz/fuzz/fuzz_$target" \
    -max_total_time="$seconds" \
    -timeout=10 \
    -rss_limit_mb=4096 \
    -artifact_prefix="$artifacts/" \
    -print_final_stats=1 \
    "$work" "$seeds"

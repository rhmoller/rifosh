#!/usr/bin/env bash
# Fails if any GPU kernel uses scratch (private) memory. Scratch is DRAM: a kernel that
# spills, or indexes a by-value argument array with a variable, writes it on every launch,
# and that slowed the kernels after it by ~8% (notes/2026-12-04-batched-forward.md).
#
#   tools/no_scratch.sh HIP_COMPILER INCLUDE_DIR ARCH FILE.hip...

set -uo pipefail
compiler=$1
include=$2
arch=$3
shift 3
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
status=0
for source in "$@"; do
    asm=$out/$(basename "$source").s
    # the build's flags that change code (CMakeLists.txt)
    if ! "$compiler" -x hip --offload-arch="$arch" --cuda-device-only -S -O3 -std=c++20 \
        -ffp-contract=on \
        -I "$include" "$source" -o "$asm"; then
        echo "no_scratch: cannot compile $source" >&2
        status=1
        continue
    fi
    # .amdhsa_kernel NAME ... .amdhsa_private_segment_fixed_size N
    if ! awk -v file="$source" '
        /^[ \t]*\.amdhsa_kernel / { kernel = $2 }
        /^[ \t]*\.amdhsa_private_segment_fixed_size / && $2 > 0 {
            printf "%s: %s uses %d bytes of scratch\n", file, kernel, $2; bad = 1 }
        END { exit bad }' "$asm"; then
        status=1
    fi
done
exit $status

#!/usr/bin/env bash
# Fails if any GPU kernel uses scratch (private) memory. Scratch is DRAM: a kernel that
# spills, or indexes a by-value argument array with a variable, writes it on every launch,
# and that slowed the kernels after it by ~8% (notes/2026-12-04-batched-forward.md).
#
# Also lists, without failing, the kernels near the register limit (NEAR or more of the 256
# VGPRs a wave has): one small change, or a new compiler, can make those spill. The list goes
# to stdout and, with --report, to FILE (one "VGPRS SOURCE KERNEL" line each, sorted), which
# tools/check.sh's summary reads.
#
#   tools/no_scratch.sh [--report FILE] HIP_COMPILER INCLUDE_DIR ARCH FILE.hip...

set -uo pipefail
NEAR=240
report=
if [[ ${1:-} == --report ]]; then
    report=$2
    shift 2
fi
compiler=$1
include=$2
arch=$3
shift 3
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
demangle=$(command -v c++filt || echo cat)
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
    # .amdhsa_kernel NAME ... .amdhsa_next_free_vgpr N ... .amdhsa_private_segment_fixed_size N
    if ! awk -v file="$source" -v near="$NEAR" -v near_out="$out/near.txt" '
        /^[ \t]*\.amdhsa_kernel / { kernel = $2 }
        /^[ \t]*\.amdhsa_next_free_vgpr / && $2 >= near {
            n = split(file, parts, "/")
            printf "%d %s %s\n", $2, parts[n], kernel >> near_out }
        /^[ \t]*\.amdhsa_private_segment_fixed_size / && $2 > 0 {
            printf "%s: %s uses %d bytes of scratch\n", file, kernel, $2; bad = 1 }
        END { exit bad }' "$asm"; then
        status=1
    fi
done
touch "$out/near.txt"
# kernel names as written: no "void", anonymous namespace or parameter list
near=$(awk '{ print $3 }' "$out/near.txt" | $demangle |
    sed -e 's/^void //' -e 's/(anonymous namespace):://g' -e 's/(.*$//' |
    paste -d' ' <(cut -d' ' -f1,2 "$out/near.txt") - | sort -k2,2 -k3)
if [[ -n $near ]]; then
    echo "no_scratch: $(wc -l <<<"$near") kernels at $NEAR or more of 256 VGPRs (near spilling):"
    sed 's/^/  /' <<<"$near"
fi
if [[ -n $report ]]; then
    printf '%s\n' "$near" | sed '/^$/d' >"$report"
fi
exit $status

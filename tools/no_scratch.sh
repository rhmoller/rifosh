#!/usr/bin/env bash
# Fails if any GPU kernel uses scratch (private) memory. Scratch is DRAM: a kernel that
# spills, or indexes a by-value argument array with a variable, writes it on every launch,
# and that slowed the kernels after it by ~8% (notes/2026-12-04-batched-forward.md).
#
# It reads the kernels the build links: each OBJECT's device code (its .hip_fatbin section,
# unbundled) says in its notes what every kernel takes, .private_segment_fixed_size bytes of
# scratch and .vgpr_count registers. Compiling the sources again, as this did, is another
# pipeline: -S stops before the device link, and what that link makes depends on the compiler
# and its flags (notes/2026-12-05-qwen4.md, the gate's blind spots).
#
# Also lists, without failing, the kernels near the register limit (NEAR or more of the 256
# VGPRs a wave has): one small change, or a new compiler, can make those spill. The list goes
# to stdout and, with --report, to FILE (one "VGPRS SOURCE KERNEL" line each, sorted), which
# tools/check.sh's summary reads.
#
# --list-only names the kernels with scratch and still passes: for builds whose kernels are
# not the ones that ship (the sanitizer builds compile them with another compiler).
#
#   tools/no_scratch.sh [--report FILE] [--list-only] HIP_COMPILER OBJECT...
#
# OBJECTs that are not kernels (not *.hip.o) are passed over.

set -uo pipefail
NEAR=230
report=
list_only=false
while [[ ${1:-} == --* ]]; do
    case $1 in
    --report)
        report=$2
        shift 2
        ;;
    --list-only)
        list_only=true
        shift
        ;;
    *)
        echo "no_scratch: unknown option $1" >&2
        exit 2
        ;;
    esac
done
compiler=$1
shift
# the compiler's own binary tools, else those on the PATH
bin=$(dirname "$(readlink -f "$(command -v "$compiler")")")
tool() {
    if [[ -x $bin/$1 ]]; then
        echo "$bin/$1"
    else
        command -v "$1"
    fi
}
objcopy=$(tool llvm-objcopy) bundler=$(tool clang-offload-bundler) readelf=$(tool llvm-readelf)
if [[ -z $objcopy || -z $bundler || -z $readelf ]]; then
    echo "no_scratch: needs llvm-objcopy, clang-offload-bundler and llvm-readelf" >&2
    exit 2
fi
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
demangle=$(command -v c++filt || echo cat)
status=0
kernels=0
touch "$out/all.txt"
for object in "$@"; do
    [[ $object == *.hip.o ]] || continue
    source=$(basename "$object" .o)
    # the device code: a bundle of the host's (empty) part and the GPU's ELF
    if ! "$objcopy" --dump-section ".hip_fatbin=$out/bundle" "$object" 2>/dev/null ||
        ! target=$("$bundler" --list --type=o --input="$out/bundle" | grep -m1 amdgcn) ||
        ! "$bundler" --unbundle --type=o --targets="$target" --input="$out/bundle" \
            --output="$out/device.elf"; then
        echo "no_scratch: no device code in $object" >&2
        status=1
        continue
    fi
    # a kernel's fields come in the order of their names: .name, then
    # .private_segment_fixed_size, then .vgpr_count
    "$readelf" --notes "$out/device.elf" | awk -v source="$source" '
        /^ +\.name:/ { kernel = $2 }
        /^ +\.private_segment_fixed_size:/ { scratch = $2 }
        /^ +\.vgpr_count:/ { print $2, source, scratch, kernel }' >>"$out/all.txt"
done
kernels=$(wc -l <"$out/all.txt")
if [[ $kernels -eq 0 ]]; then
    echo "no_scratch: no kernels found" >&2
    exit 1
fi
# kernel names as written: no "void", anonymous namespace or parameter list
awk '{ print $4 }' "$out/all.txt" | $demangle |
    sed -e 's/^void //' -e 's/(anonymous namespace):://g' -e 's/(.*$//' |
    paste -d' ' <(cut -d' ' -f1-3 "$out/all.txt") - | sort -k2,2 -k4 >"$out/named.txt"
spilling=$(awk '$3 > 0 { printf "%s: %s uses %d bytes of scratch\n", $2, substr($0, index($0, $4)), $3 }' "$out/named.txt")
if [[ -n $spilling ]]; then
    echo "$spilling"
    echo "no_scratch: $(wc -l <<<"$spilling") of $kernels kernels use scratch"
    $list_only || status=1
fi
near=$(awk -v near="$NEAR" '$1 >= near { print $1, $2, substr($0, index($0, $4)) }' "$out/named.txt")
if [[ -n $near ]]; then
    echo "no_scratch: $(wc -l <<<"$near") kernels at $NEAR or more of 256 VGPRs (near spilling):"
    sed 's/^/  /' <<<"$near"
fi
if [[ -n $report ]]; then
    printf '%s\n' "$near" | sed '/^$/d' >"$report"
fi
echo "no_scratch: $kernels kernels read"
exit $status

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
# --baseline FILE is for builds whose kernels are not the ones that ship: the sanitizer
# builds compile them with the system's compiler, whose device code spills where ROCm's does
# not. There the kernels with scratch must be the ones FILE lists (one "SOURCE: KERNEL" a
# line, # comments): a kernel that spills and is not listed fails, since a change that makes
# it spill there has brought it near spilling where it ships; and so does a line whose
# kernel no longer spills, so that its line goes. --write-baseline FILE writes the list as it
# is now (after a compiler update, or a change that is meant to move it) and passes.
#
#   tools/no_scratch.sh [--report FILE] [--baseline FILE | --write-baseline FILE]
#                       HIP_COMPILER OBJECT...
#
# OBJECTs that are not kernels (not *.hip.o) are passed over.

set -uo pipefail
NEAR=230
report=
baseline=
write_baseline=
while [[ ${1:-} == --* ]]; do
    case $1 in
    --report)
        report=$2
        shift 2
        ;;
    --baseline)
        baseline=$2
        shift 2
        ;;
    --write-baseline)
        write_baseline=$2
        shift 2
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
    [[ -n $baseline$write_baseline ]] || status=1
fi
# the kernels with scratch as the baseline names them: "SOURCE: KERNEL", sorted
awk '$3 > 0 { printf "%s: %s\n", $2, substr($0, index($0, $4)) }' "$out/named.txt" |
    LC_ALL=C sort >"$out/spills.txt"
version=$("$compiler" --version | head -n1)
if [[ -n $write_baseline ]]; then
    {
        cat <<EOF
# Kernels that use scratch when the system's compiler builds them: the sanitizer and
# clang-tidy builds (tools/no_scratch.sh --baseline, the test kernels.no_scratch there).
# ROCm's compiler builds what ships and spills none of them; there no kernel may.
#
# One line a kernel: SOURCE: KERNEL. The check fails on a kernel that spills and is not
# listed, and on a line whose kernel no longer spills. After a compiler update, or a change
# meant to move it, the list is written again, and the commit says which:
#   tools/no_scratch.sh --write-baseline tests/system_compiler_spills.txt clang++ \\
#       build/asan/src/CMakeFiles/rifosh_gpu.dir/kernels/*.hip.o
#
# Made with: $version
EOF
        cat "$out/spills.txt"
    } >"$write_baseline"
    echo "no_scratch: wrote $(wc -l <"$out/spills.txt") kernels to $write_baseline"
elif [[ -n $baseline ]]; then
    if [[ ! -f $baseline ]]; then
        echo "no_scratch: no baseline $baseline" >&2
        exit 2
    fi
    grep -v -e '^#' -e '^$' "$baseline" | LC_ALL=C sort >"$out/listed.txt"
    new=$(LC_ALL=C comm -23 "$out/spills.txt" "$out/listed.txt")
    gone=$(LC_ALL=C comm -13 "$out/spills.txt" "$out/listed.txt")
    if [[ -n $new ]]; then
        echo "no_scratch: kernels that use scratch and are not in $baseline:"
        sed 's/^/  /' <<<"$new"
        status=1
    fi
    if [[ -n $gone ]]; then
        echo "no_scratch: lines of $baseline whose kernel uses no scratch now (delete them):"
        sed 's/^/  /' <<<"$gone"
        status=1
    fi
    made_with=$(sed -n 's/^# Made with: //p' "$baseline")
    if [[ $status -ne 0 && $made_with != "$version" ]]; then
        echo "no_scratch: the baseline was made with '$made_with'; this is '$version'." \
            "If only the compiler changed, write it again (--write-baseline)."
    fi
    [[ $status -ne 0 ]] || echo "no_scratch: the kernels with scratch are the baseline's"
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

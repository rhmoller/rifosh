#!/usr/bin/env bash
# Prints a hash of every GPU kernel's instructions, for telling whether a change to the
# kernels' sources changed what runs: a move of shared code that changes no line of the
# output changed no kernel.
#
# It reads the kernels the build links, as tools/no_scratch.sh does: each OBJECT's device code
# (its .hip_fatbin section, unbundled), disassembled without addresses, so that a kernel
# moved to another place or file keeps its hash. One "HASH OBJECT KERNEL" line a function,
# sorted by object and kernel.
#
#   tools/kernel_code.sh HIP_COMPILER OBJECT... > before.txt
#   (the change, and the build)
#   tools/kernel_code.sh HIP_COMPILER OBJECT... | diff before.txt -
#
# OBJECTs that are not kernels (not *.hip.o) are passed over.

set -uo pipefail
if [[ $# -lt 2 ]]; then
    echo "usage: kernel_code.sh HIP_COMPILER OBJECT..." >&2
    exit 2
fi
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
objcopy=$(tool llvm-objcopy) bundler=$(tool clang-offload-bundler) objdump=$(tool llvm-objdump)
if [[ -z $objcopy || -z $bundler || -z $objdump ]]; then
    echo "kernel_code: needs llvm-objcopy, clang-offload-bundler and llvm-objdump" >&2
    exit 2
fi
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
status=0
for object in "$@"; do
    [[ $object == *.hip.o ]] || continue
    source=$(basename "$object" .o)
    if ! "$objcopy" --dump-section ".hip_fatbin=$out/bundle" "$object" 2>/dev/null ||
        ! target=$("$bundler" --list --type=o --input="$out/bundle" | grep -m1 amdgcn) ||
        ! "$bundler" --unbundle --type=o --targets="$target" --input="$out/bundle" \
            --output="$out/device.elf"; then
        echo "kernel_code: no device code in $object" >&2
        status=1
        continue
    fi
    # a function starts at "<name>:" and ends at the next; its lines go through md5sum
    "$objdump" -d -C --mcpu="${target##*-}" --no-show-raw-insn --no-leading-addr \
        "$out/device.elf" | awk -v source="$source" -v dir="$out" '
        function flush() {
            if (name == "") return
            file = dir "/function"
            printf "%s", body > file
            close(file)
            "md5sum < " file | getline line
            close("md5sum < " file)
            split(line, field, " ")
            print field[1], source, name
        }
        /^<.*>:$/ { flush(); name = substr($0, 2, length($0) - 3); body = ""; next }
        # the comment of each line begins with its address in the object: left out, so that a
        # kernel is the same wherever it lies (the bytes after it stay, branches are relative)
        # "..." is the zeroes up to the next function, which depend on what follows
        name != "" && NF && $0 !~ /^[ \t]*\.\.\.$/ {
            sub(/\/\/ [0-9A-F]+: /, "// ")
            # the line of a branch names its target as <KERNEL+0x..>: the name is left out, so
            # that a kernel keeps its hash when the types of its arguments are renamed
            sub(/<.*\+0x/, "<+0x")
            body = body $0 "\n"
        }
        END { flush() }'
done | sort -k2
exit $status

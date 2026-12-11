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
#
# A kernel reads a table of its object by the distance from an instruction to it (s_getpc_b64,
# then s_add_u32 of the distance), which changes when anything before the table grows, a
# longer name among them. That distance is hashed as the symbol and offset it reaches.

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
    # the symbols by address, for what a distance reaches
    "$(tool llvm-nm)" -C -n --defined-only "$out/device.elf" >"$out/symbols"
    # a function starts at "<name>:" and ends at the next; its lines go through md5sum
    "$objdump" -d -C --mcpu="${target##*-}" --no-show-raw-insn --no-leading-addr \
        "$out/device.elf" | awk -v source="$source" -v dir="$out" '
        function hex(text,    i, n, c) {
            n = 0
            text = tolower(text)
            sub(/^0x/, "", text)
            for (i = 1; i <= length(text); i++) {
                c = index("0123456789abcdef", substr(text, i, 1))
                n = n * 16 + c - 1
            }
            return n
        }
        # the symbol at or before an address, and how far past it: "<name+0x..>", the name
        # without its argument types
        function reached(at,    lo, hi, mid, name) {
            lo = 0
            hi = count
            while (lo < hi) {
                mid = int((lo + hi + 1) / 2)
                if (address[mid] <= at) lo = mid; else hi = mid - 1
            }
            name = symbol[lo]
            sub(/\(.*/, "", name)
            return sprintf("<%s+0x%x>", name, at - address[lo])
        }
        BEGIN {
            count = 0
            address[0] = 0
            symbol[0] = "?"
            while ((getline line < (dir "/symbols")) > 0) {
                split(line, f, " ")
                count++
                address[count] = hex(f[1])
                symbol[count] = substr(line, length(f[1]) + length(f[2]) + 3)
            }
        }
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
            here = match($0, /\/\/ [0-9A-F]+: /) ? hex(substr($0, RSTART + 3, RLENGTH - 5)) : -1
            # after s_getpc_b64 (the address of the next instruction), s_add_u32 of the same
            # register adds a distance: hashed as what it reaches
            if (pc >= 0 && $1 == "s_add_u32" && $2 == register "," && $3 == register "," &&
                $4 ~ /^0x/) {
                distance = hex($4)
                if (distance >= 2147483648) distance -= 4294967296
                $0 = "\ts_add_u32 " register ", " register ", " reached(pc + distance)
            }
            pc = -1
            if ($1 == "s_getpc_b64" && here >= 0) {
                pc = here + 4
                register = $2
                sub(/\[/, "", register)
                sub(/:.*/, "", register)
                register = "s" substr(register, 2)
            }
            sub(/\/\/ [0-9A-F]+: /, "// ")
            # the line of a branch names its target as <KERNEL+0x..>: the name is left out, so
            # that a kernel keeps its hash when the types of its arguments are renamed
            sub(/<.*\+0x/, "<+0x")
            body = body $0 "\n"
        }
        END { flush() }'
done | sort -k2
exit $status

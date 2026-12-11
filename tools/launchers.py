#!/usr/bin/env python3
"""Finds the kernels' launchers that no GPU test calls.

A launcher is a function a kernel file exports (an external symbol of an object of
src/kernels/*.hip): the host's way into a kernel. CLAUDE.md asks of each a test in tests/gpu/
against a CPU reference; this holds the half a tool can decide, that a test in tests/gpu/
calls it. A model's test (tests/model/) is no such test: it needs the model's file, and says
only that a whole pass came out right. The audit of 2026-12-06 found seven of Qwen4's without
one, by hand (notes/2026-12-06-audit.md).

Reads the symbols of a configured build's objects (nm), as tools/exports.py does. Each
launcher without a test gets one, or a line in UNTESTED below with why it has none. A
ratchet: a new one fails, and so does an UNTESTED line that has since got its test or lost
its launcher.

    tools/launchers.py [BUILD_DIR]      # default build/release
"""

import sys
from pathlib import Path

import exports

ROOT = Path(__file__).resolve().parent.parent

# Launchers that stay without a test in tests/gpu/: name -> why.
UNTESTED = {
}


def main():
    if len(sys.argv) > 2 or sys.argv[1:2] in (["-h"], ["--help"]):
        print(__doc__.strip(), file=sys.stderr)
        return 2
    build = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "build" / "release"
    if not (build / "build.ninja").is_file():
        print(f"launchers: {build} is not a configured build", file=sys.stderr)
        return 2

    launchers = {}              # symbol -> the kernel file defining it
    tests = {}                  # symbol -> a file of tests/gpu/ calling it
    for obj in exports.objects(build):
        src = exports.source_of(obj)
        kernel = src.startswith("src/kernels/") and src.endswith(".hip")
        test = src.startswith("tests/gpu/")
        if not (kernel or test):
            continue
        if not (build / obj).is_file():
            print(f"launchers: {obj} is not built; build first", file=sys.stderr)
            return 2
        defined, undefined = exports.symbols(build, obj)
        for name in defined if kernel else ():
            launchers[name] = src
        for name in undefined if test else ():
            tests.setdefault(name, src)
    if not launchers:
        print(f"launchers: {build} builds no kernels (a build without HIP?)", file=sys.stderr)
        return 2

    errors = []
    for name, src in sorted(launchers.items(), key=lambda kv: (kv[1], kv[0])):
        if name in tests and name in UNTESTED:
            errors.append(f"{name}: in UNTESTED, but {tests[name]} calls it; delete its line "
                          "(tools/launchers.py)")
        elif name not in tests and name not in UNTESTED:
            errors.append(f"{src}: {name}: no test in tests/gpu/ calls it")
    for name in sorted(set(UNTESTED) - set(launchers)):
        errors.append(f"{name}: in UNTESTED but no longer a launcher; delete its line")

    for e in errors:
        print(e)
    if errors:
        print(f"launchers: {len(errors)} launcher(s) without a GPU test, or stale UNTESTED "
              "lines", file=sys.stderr)
        return 1
    print(f"launchers: {len(launchers)} launchers of src/kernels/, each called by a test in "
          "tests/gpu/" + (f" or listed ({len(UNTESTED)})" if UNTESTED else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())

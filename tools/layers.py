#!/usr/bin/env python3
"""Checks which files of src/ may include which: the engine's module boundaries.

Every file of src/ belongs to one module (MODULES, by file name; the first pattern that
matches wins), and a module may include only the modules ALLOWED names for it. A file that
no pattern matches is an error too, so a new file gets a module when it is written. Also
fails on any cycle of includes between files, which header guards would otherwise hide.

The rules say what the code already is, so that it stays that way: the models know
nothing of each other, the shared code knows none of them (only the engine's one file a model,
rf_engine_<model>.c, joins them), the server reaches a model only through the engine, and
the command line names the families (rf_families.c) and no more of them than that. Tests,
benchmarks and fuzz targets may include anything.

    tools/layers.py           # check; prints each violation, exits 1 if there is any
    tools/layers.py --graph   # print the module graph as it is (edges and counts)

Only `#include "..."` lines are read: system headers are not the project's. An include
under #if counts as though it were always taken.
"""

import fnmatch
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"

# (module, file patterns relative to src/). Order matters: the first match wins.
MODULES = [
    # Inkling 2: the model, its forward pass, the DSpark drafter, tiered attention.
    ("inkling", ["rf_inkling*"]),
    # Qwen4: the model, its forward pass and state, the MTP drafter.
    ("qwen4", ["rf_qwen4*"]),
    # NemoChonk Nano: the model and its forward pass.
    ("nemochonk", ["rf_nemochonk*"]),
    # Muse Glimmer: the model, its forward pass, DFlash-2 drafter and ViT-G/14 vision encoder.
    ("muse", ["rf_muse*"]),
    # Each model behind the engine: the one place a model meets the shared code above it.
    ("engine_inkling", ["rf_engine_inkling.[ch]"]),
    ("engine_qwen4", ["rf_engine_qwen4.[ch]"]),
    ("engine_nemochonk", ["rf_engine_nemochonk.[ch]"]),
    ("engine_muse", ["rf_engine_muse.[ch]"]),
    ("engine", ["rf_engine.[ch]", "rf_engine_model.h"]),
    # The chat templates (Qwen4's is text, not the model: it needs nothing of rf_qwen4*).
    ("chat", ["rf_chat*"]),
    ("server", ["rf_server*.[ch]"]),
    # The command line, and the list of families it hands to the engine and the server.
    ("app", ["main.c", "rf_families.[ch]"]),
    # Kernels. Those of one model; then those shared by weight format (gemm, the MoE
    # products), which launch for either model and know neither.
    ("kernels_inkling", ["kernels/inkling*"]),
    ("kernels_qwen4", ["kernels/qwen4*"]),
    ("kernels_nemochonk", ["kernels/nemochonk*"]),
    ("kernels_muse", ["kernels/muse*"]),
    ("kernels", ["kernels/*"]),
    # Everything no one model owns: files, GGUF, quant formats, tokenizer, JSON, HTTP,
    # sampling, the speculative loop, the GPU runtime, and the launchers of rf_ops.h and
    # rf_kernels.h.
    ("core", ["rf_*"]),
]

ALLOWED = {
    "core": {"core"},
    "chat": {"core", "chat"},
    "inkling": {"core", "inkling"},
    "qwen4": {"core", "qwen4"},
    "nemochonk": {"core", "nemochonk"},
    "muse": {"core", "muse"},
    "engine": {"core", "chat", "engine"},
    "engine_inkling": {"core", "chat", "engine", "engine_inkling", "inkling"},
    "engine_qwen4": {"core", "chat", "engine", "engine_qwen4", "qwen4"},
    "engine_nemochonk": {"core", "chat", "engine", "engine_nemochonk", "nemochonk"},
    "engine_muse": {"core", "chat", "engine", "engine_muse", "muse"},
    "server": {"core", "chat", "engine", "server"},
    "app": {"core", "engine", "server", "app", "engine_inkling", "engine_qwen4", "engine_nemochonk",
            "engine_muse"},
    "kernels": {"core", "kernels"},
    "kernels_inkling": {"core", "inkling", "kernels", "kernels_inkling"},
    "kernels_qwen4": {"core", "qwen4", "kernels", "kernels_qwen4"},
    "kernels_nemochonk": {"core", "nemochonk", "kernels", "kernels_nemochonk"},
    "kernels_muse": {"core", "muse", "kernels", "kernels_muse"},
}

# Known violations, each with why it stands: a ratchet. A new one fails; one that is gone
# fails too, so that its line is deleted here.
EXCEPTIONS: set[tuple[str, str]] = set()

INCLUDE = re.compile(r'^\s*#\s*include\s*"([^"]+)"', re.MULTILINE)


def module_of(rel):
    for module, patterns in MODULES:
        if any(fnmatch.fnmatchcase(rel, p) for p in patterns):
            return module
    return None


def sources():
    return sorted(p for p in SRC.rglob("*")
                  if p.is_file() and p.suffix in (".c", ".h", ".hip"))


def resolve(path, name):
    """The src file an include names: beside the includer, else at src/ (the include path)."""
    for base in (path.parent, SRC):
        candidate = (base / name).resolve()
        if candidate.is_file() and SRC in candidate.parents:
            return candidate.relative_to(SRC).as_posix()
    return None


def include_graph():
    graph = {}
    for path in sources():
        rel = path.relative_to(SRC).as_posix()
        names = INCLUDE.findall(path.read_text(encoding="utf-8"))
        graph[rel] = [(n, resolve(path, n)) for n in names]
    return graph


def cycles(graph):
    """Each cycle once, as the files in include order, starting from its least file."""
    edges = {f: sorted({t for _, t in incs if t}) for f, incs in graph.items()}
    found, state, stack = set(), {}, []

    def visit(f):
        state[f] = "open"
        stack.append(f)
        for t in edges.get(f, []):
            if state.get(t) == "open":
                cycle = stack[stack.index(t):]
                i = cycle.index(min(cycle))
                found.add(tuple(cycle[i:] + cycle[:i]))
            elif t not in state:
                visit(t)
        stack.pop()
        state[f] = "done"

    for f in sorted(edges):
        if f not in state:
            visit(f)
    return sorted(found)


def check(graph):
    errors, seen_exceptions = [], set()
    for rel in sorted(graph):
        mod = module_of(rel)
        if mod is None:
            errors.append(f"src/{rel}: in no module (add it to MODULES in tools/layers.py)")
            continue
        for name, target in graph[rel]:
            if target is None:
                continue  # not a src file: the compiler finds it elsewhere
            to = module_of(target)
            if to in ALLOWED[mod]:
                continue
            if (rel, target) in EXCEPTIONS:
                seen_exceptions.add((rel, target))
                continue
            errors.append(f"src/{rel}: includes {name} ({to}); {mod} may include "
                          f"only {', '.join(sorted(ALLOWED[mod]))}")
    for rel, target in sorted(EXCEPTIONS - seen_exceptions):
        errors.append(f"src/{rel} no longer includes {target}: delete its line in "
                      "EXCEPTIONS (tools/layers.py)")
    for cycle in cycles(graph):
        errors.append("include cycle: " + " -> ".join(cycle + (cycle[0],)))
    return errors


def main():
    unknown = set(ALLOWED) ^ {m for m, _ in MODULES}
    assert not unknown, f"modules in MODULES or ALLOWED but not both: {unknown}"
    graph = include_graph()
    if sys.argv[1:] == ["--graph"]:
        counts = defaultdict(int)
        for rel, incs in graph.items():
            for _, target in incs:
                if target:
                    counts[(module_of(rel), module_of(target))] += 1
        for (a, b), n in sorted(counts.items()):
            if a != b:
                print(f"{a} -> {b}: {n}")
        return 0
    if sys.argv[1:]:
        print(__doc__.strip(), file=sys.stderr)
        return 2
    errors = check(graph)
    for e in errors:
        print(e)
    if errors:
        print(f"layers: {len(errors)} violation(s)", file=sys.stderr)
        return 1
    print(f"layers: {len(graph)} files, {len(MODULES)} modules, no violations")
    return 0


if __name__ == "__main__":
    sys.exit(main())

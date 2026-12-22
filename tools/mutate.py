#!/usr/bin/env python3
"""Mutation testing of the engine's host C: would the tests notice a bug here?

For each FILE (a .c file of src/), finds the places a small bug could go by walking the
file's syntax tree (libclang): a relational operator turned into its neighbour or negation,
+ into -, && into ||, a compound assignment into its opposite, a `!` dropped, ++ into --,
true into false. Each such change is a mutant. Each is compiled into a copy of the tree and
the tests that exercise the file are run (TESTS below, else every host test). A mutant the
tests fail on is killed; one they pass is a survivor: a bug the tests would miss, or a change
that changes nothing (an equivalent mutant).

    tools/mutate.py [options] [FILE...]    (default: every file TESTS names)
      --jobs N        mutants built and tested at a time (default 8), each in its own copy
      --function F    only mutants inside the functions named F (repeatable)
      --sample N      at most N mutants a file, chosen evenly (default: all)
      --list          print the mutants, run nothing
      --baseline      fail only on survivors not in tests/surviving_mutants.txt, and on
                      lines there that now die (the ratchet the full gate runs)

The copies live in build/mutate/w<i>/: the working tree's files (tracked and untracked,
uncommitted changes included) and a host-only build of the `mutate` preset: AddressSanitizer
and UBSan, so a mutant that reads out of bounds is killed too, and no -Werror, as a warning
is not a test failure. The working tree itself is never written. A mutant that does not
compile is counted apart, neither killed nor surviving.

A survivor's line is `FILE: FUNCTION: OLD -> NEW: the source line, trimmed`, the same in
tests/surviving_mutants.txt, where a `# ...` after it says why it stays (equivalent, or
not worth a test).
"""

import argparse
import concurrent.futures as futures
import json
import os
import queue
import shlex
import signal
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import clang.cindex as ci

ROOT = Path(__file__).resolve().parent.parent
WORK = ROOT / "build" / "mutate"
BASELINE = ROOT / "tests" / "surviving_mutants.txt"

# The CTest regex of the tests that exercise a file; a file not listed runs every host test.
# test_tokenizer_llama and _qwen4 check real vocabularies against llama.cpp, and need the
# models (RIFOSH_MODEL, RIFOSH_QWEN4; tools/check.sh sets them where this machine keeps them).
TESTS = {
    "src/rf_buf.c": None,
    "src/rf_chat.c": "^(test_chat|fuzz_corpus\\.chat)$",
    "src/rf_chat_inkling.c": "^(test_chat|fuzz_corpus\\.chat)$",
    "src/rf_chat_qwen4.c": "^(test_chat|fuzz_corpus\\.chat)$",
    "src/rf_cursor.c": "^(test_cursor|test_gguf|test_tensor_file|fuzz_corpus\\.(cursor|gguf))$",
    "src/rf_engine.c": "^(test_engine_toy|test_family_toy)$",
    "src/rf_gguf.c": "^(test_gguf|test_vocab|test_tokenizer(_llama|_qwen4)?|fuzz_corpus\\.(gguf|tokenize))$",
    "src/rf_http.c": "^(test_http|fuzz_corpus\\.http)$",
    "src/rf_json.c": "^(test_json|test_chat|fuzz_corpus\\.(json|chat))$",
    "src/rf_quant.c": "^test_quant$",
    "src/rf_dflash_walk.c": "^test_dflash_walk$",
    "src/rf_sample.c": "^test_sample$",
    "src/rf_server.c": "^(test_server_toy\\..*|fuzz_corpus\\.serve)$",
    "src/rf_spec.c": "^test_spec_run$",
    "src/rf_tokenizer.c": "^(test_tokenizer(_llama|_qwen4)?|fuzz_corpus\\.tokenize)$",
    "src/rf_vocab.c": "^(test_vocab|test_tokenizer(_llama|_qwen4)?)$",
}

BINARY = {
    "<": ["<=", ">="], "<=": ["<", ">"], ">": [">=", "<="], ">=": [">", "<"],
    "==": ["!="], "!=": ["=="],
    "+": ["-"], "-": ["+"], "*": ["/"], "/": ["*"], "%": ["/"],
    "&&": ["||"], "||": ["&&"],
    "&": ["|"], "|": ["&"], "<<": [">>"], ">>": ["<<"],
    "+=": ["-="], "-=": ["+="], "*=": ["/="], "|=": ["&="], "&=": ["|="],
}
UNARY = {"!": [""], "++": ["--"], "--": ["++"], "-": [""], "~": [""]}
LITERAL = {"true": "false", "false": "true"}


@dataclass
class Mutant:
    file: str        # relative to the root
    function: str
    offset: int      # byte offset of the token replaced
    old: str
    new: str
    line: int
    text: str        # the source line, trimmed
    nth: int = 1     # which of the function's lines like this one, and of its tokens `old`

    def key(self):
        which = f" #{self.nth}" if self.nth > 1 else ""
        return (f"{self.file}: {self.function}: {self.old}{which} -> {self.new or '(nothing)'}: "
                f"{self.text}")


def compile_args(build, rel):
    commands = json.loads((build / "compile_commands.json").read_text())
    for c in commands:
        if Path(c["file"]).resolve() == (ROOT / rel).resolve():
            args = shlex.split(c["command"]) if "command" in c else c["arguments"]
            keep = []
            i = 1
            while i < len(args):
                a = args[i]
                if a in ("-D", "-I", "-isystem") and i + 1 < len(args):
                    keep.extend((a, args[i + 1]))
                    i += 2
                    continue
                if a.startswith(("-D", "-I", "-std", "-isystem")):
                    keep.append(a)
                i += 1
            resource = subprocess.run(["clang", "-print-resource-dir"], capture_output=True,
                                      text=True, errors="replace", check=True).stdout.strip()
            return keep + ["-resource-dir", resource]
    raise SystemExit(f"mutate: {rel} is not in {build}/compile_commands.json")


def mutants_of(rel, args, functions):
    path = ROOT / rel
    source = path.read_bytes()
    tu = ci.Index.create().parse(str(path), args=args)
    errors = [d for d in tu.diagnostics if d.severity >= ci.Diagnostic.Error]
    if errors:
        raise SystemExit(f"mutate: libclang cannot parse {rel}: {errors[0]}")
    lines = source.decode().splitlines()
    found, seen = [], set()

    def add(function, token, new):
        loc = token.extent.start
        if token.location.file is None or Path(token.location.file.name) != path:
            return
        if (loc.offset, new) in seen:
            return
        seen.add((loc.offset, new))
        found.append(Mutant(rel, function, loc.offset, token.spelling, new, loc.line,
                            " ".join(lines[loc.line - 1].split())))

    def in_macro(cursor):
        # a cursor from a macro's expansion has its spelling location elsewhere
        start = cursor.extent.start
        return source[start.offset:start.offset + 1] == b"" or \
            cursor.location.file is None or Path(cursor.location.file.name) != path

    def walk(cursor, function):
        for child in cursor.get_children():
            kind = child.kind
            if kind == ci.CursorKind.FUNCTION_DECL and child.is_definition():
                if Path(child.location.file.name) == path and \
                        (not functions or child.spelling in functions):
                    walk(child, child.spelling)
                continue
            if function is None:
                continue
            if kind in (ci.CursorKind.BINARY_OPERATOR,
                        ci.CursorKind.COMPOUND_ASSIGNMENT_OPERATOR) and not in_macro(child):
                kids = list(child.get_children())
                if len(kids) == 2:
                    lhs_end, rhs_start = kids[0].extent.end.offset, kids[1].extent.start.offset
                    for t in child.get_tokens():
                        if lhs_end <= t.extent.start.offset < rhs_start and t.spelling in BINARY:
                            for new in BINARY[t.spelling]:
                                add(function, t, new)
                            break
            elif kind == ci.CursorKind.UNARY_OPERATOR and not in_macro(child):
                tokens = list(child.get_tokens())
                kids = list(child.get_children())
                for t in (tokens[:1] + tokens[-1:]) if tokens and kids else []:
                    operand = kids[0].extent
                    outside = t.extent.end.offset <= operand.start.offset or \
                        t.extent.start.offset >= operand.end.offset
                    if outside and t.spelling in UNARY:
                        for new in UNARY[t.spelling]:
                            add(function, t, new)
                        break
            elif kind == ci.CursorKind.CXX_BOOL_LITERAL_EXPR and not in_macro(child):
                for t in child.get_tokens():
                    if t.spelling in LITERAL:
                        add(function, t, LITERAL[t.spelling])
            walk(child, function)

    walk(tu.cursor, None)
    found.sort(key=lambda m: (m.offset, m.new))
    offsets = {}
    for m in found:
        same = offsets.setdefault((m.function, m.text, m.old), [])
        if m.offset not in same:
            same.append(m.offset)
        m.nth = same.index(m.offset) + 1
    return found


def sample(mutants, n):
    if n is None or len(mutants) <= n:
        return mutants
    step = len(mutants) / n
    return [mutants[int(i * step)] for i in range(n)]


def tree_files():
    out = subprocess.run(["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                         cwd=ROOT, capture_output=True, check=True).stdout
    return [f for f in out.decode().split("\0") if f and (ROOT / f).is_file()]


def prepare(worker, files):
    """Syncs the working tree into a worker's copy and builds it once."""
    tree = WORK / f"w{worker}"
    tree.mkdir(parents=True, exist_ok=True)
    listing = "\n".join(files) + "\n"
    # By content, not times: a file a mutant left restored must stay newer than its object.
    subprocess.run(["rsync", "-rlp", "--checksum", "--files-from=-", f"{ROOT}/", f"{tree}/"],
                   input=listing, text=True, errors="replace", check=True)
    subprocess.run(["cmake", "--preset", "mutate"], cwd=tree, check=True,
                   stdout=subprocess.DEVNULL)
    build = subprocess.run(["cmake", "--build", "--preset", "mutate"], cwd=tree,
                           capture_output=True, text=True, errors="replace")
    if build.returncode != 0:
        raise SystemExit(f"mutate: the unmutated tree does not build:\n{build.stdout[-3000:]}")
    return tree


def run_tests(tree, regex, timeout):
    """Whether the tests pass, and their output. A run past timeout seconds is a failure: its
    process group is killed (ctest's own --timeout gives way to a test's TIMEOUT property)."""
    select = ["-R", regex] if regex else ["-LE", "model"]
    with subprocess.Popen(["ctest", "--preset", "mutate", "--stop-on-failure", "-j4", *select],
                          cwd=tree, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, errors="replace",
                          start_new_session=True) as proc:
        try:
            out, _ = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(proc.pid, signal.SIGKILL)
            out, _ = proc.communicate()
            return False, out + f"\n(killed after {timeout} s)"
    return proc.returncode == 0, out


def targets(tree, regex):
    """The executables of the tests regex selects (all, if regex is None)."""
    if regex is None:
        return ["all"]
    out = subprocess.run(["ctest", "--preset", "mutate", "-N", "-R", regex], cwd=tree,
                         capture_output=True, text=True, errors="replace", check=True).stdout
    names = [line.split(":", 1)[1].strip() for line in out.splitlines()
             if line.strip().startswith("Test") and "#" in line]
    def target(name):
        if name.startswith("fuzz_corpus."):
            return f"fuzz_{name.split('.', 1)[1]}_replay"
        if name.startswith("test_server_toy."):
            return "rifosh_toy"  # the binary the Python test starts
        return name
    return sorted({target(n) for n in names})


def try_mutant(tree, m, regex, timeout, build_targets):
    path = tree / m.file
    original = path.read_bytes()
    old = m.old.encode()
    assert original[m.offset:m.offset + len(old)] == old, m.key()
    path.write_bytes(original[:m.offset] + m.new.encode() + original[m.offset + len(old):])
    try:
        build = subprocess.run(["cmake", "--build", "--preset", "mutate", "--target",
                                *build_targets], cwd=tree, capture_output=True, text=True, errors="replace")
        if build.returncode != 0:
            return "invalid"
        passed, _ = run_tests(tree, regex, timeout)
        return "survived" if passed else "killed"
    finally:
        path.write_bytes(original)


def read_baseline():
    kept = {}
    if BASELINE.exists():
        for line in BASELINE.read_text().splitlines():
            if line.strip() and not line.startswith("#"):
                key, _, why = line.partition("  # ")
                kept[key.rstrip()] = why
    return kept


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--function", action="append", default=[])
    ap.add_argument("--sample", type=int)
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--baseline", action="store_true")
    opts = ap.parse_args()

    rels = []
    for f in opts.files or [str(ROOT / rel) for rel in TESTS]:
        rel = (Path.cwd() / f).resolve().relative_to(ROOT).as_posix()
        if not (rel.startswith("src/") and rel.endswith(".c")):
            raise SystemExit(f"mutate: {f}: only host C of src/ is mutated")
        rels.append(rel)

    missing = [v for v in ("RIFOSH_MODEL", "RIFOSH_QWEN4") if not os.environ.get(v)]
    if missing:
        print(f"mutate: {' and '.join(missing)} unset: the real-vocabulary tokenizer tests are "
              "skipped, and more of the tokenizer's mutants survive", file=sys.stderr)
    asan = ROOT / "build" / "asan"
    if not (asan / "compile_commands.json").exists():
        raise SystemExit("mutate: configure the asan preset first (its compile commands)")
    plan = []
    for rel in rels:
        ms = sample(mutants_of(rel, compile_args(asan, rel), set(opts.function)), opts.sample)
        plan += ms
        print(f"{rel}: {len(ms)} mutants", file=sys.stderr)
    if opts.list:
        for m in plan:
            print(f"{m.file}:{m.line}: {m.key()}")
        return 0
    if not plan:
        return 0

    started = time.monotonic()
    files = tree_files()
    jobs = max(1, min(opts.jobs, len(plan)))
    with futures.ThreadPoolExecutor(jobs) as pool:
        trees = list(pool.map(lambda w: prepare(w, files), range(jobs)))
    # the tests' own time, unmutated, sets each mutant's timeout (an infinite loop is killed)
    timeouts = {}
    for rel in rels:
        t0 = time.monotonic()
        passed, out = run_tests(trees[0], TESTS.get(rel), 600)
        if not passed:
            raise SystemExit(f"mutate: the tests of {rel} fail unmutated:\n{out[-3000:]}")
        timeouts[rel] = max(10, int(10 * (time.monotonic() - t0)))
    build_targets = {rel: targets(trees[0], TESTS.get(rel)) for rel in rels}

    free = queue.Queue()
    for t in trees:
        free.put(t)
    results, lock, done = [], threading.Lock(), [0]

    def one(m):
        tree = free.get()
        try:
            outcome = try_mutant(tree, m, TESTS.get(m.file), timeouts[m.file],
                                 build_targets[m.file])
        finally:
            free.put(tree)
        with lock:
            done[0] += 1
            if outcome == "survived":
                print(f"survived  {m.file}:{m.line}: {m.key()}", flush=True)
            if done[0] % 50 == 0:
                print(f"  {done[0]}/{len(plan)} mutants", file=sys.stderr, flush=True)
        return outcome

    with futures.ThreadPoolExecutor(jobs) as pool:
        results = list(zip(plan, pool.map(one, plan)))

    status = 0
    for rel in rels:
        mine = [o for m, o in results if m.file == rel]
        killed, survived = mine.count("killed"), mine.count("survived")
        score = 100.0 * killed / max(1, killed + survived)
        print(f"{rel}: {killed} killed, {survived} survived, {mine.count('invalid')} did not "
              f"compile: {score:.1f}% killed", file=sys.stderr)
    if opts.baseline:
        kept = read_baseline()
        survivors = {m.key() for m, o in results if o == "survived"}
        tried = {m.key() for m, o in results if o != "invalid"}
        new = sorted(survivors - set(kept))
        dead = sorted(k for k in kept if k in tried and k not in survivors)
        for k in new:
            print(f"new survivor: {k}")
        for k in dead:
            print(f"now killed, delete from {BASELINE.relative_to(ROOT)}: {k}")
        status = 1 if new or dead else 0
    print(f"mutate: {len(plan)} mutants in {time.monotonic() - started:.0f} s", file=sys.stderr)
    return status


if __name__ == "__main__":
    sys.exit(main())

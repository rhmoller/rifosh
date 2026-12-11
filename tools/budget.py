#!/usr/bin/env python3
"""Where a token's time goes: from a rocprofv3 kernel trace to the decode budget's table.

    tools/budget.py [--rows FILE] [--instances] [--tokens N] [--marker REGEX] TRACE.csv
    tools/budget.py [the same options] -- COMMAND [ARG...]

    tools/budget.py --rows tools/budget/inkling.rows -- \\
        build/release/src/rifosh generate "$RIFOSH_MODEL" -p "The capital of France is" -n 64

With a command it takes the trace itself (rocprofv3 --kernel-trace --output-format csv, into a
temporary directory). The trace is cut into passes at the kernel that ends one (--marker,
default the argmax a greedy pass ends with); the first pass is the prompt's, and the rest are
the decode tokens, or the last N with --tokens (a prompt of more than one pass, a drafter's
rounds). For each row of the table it prints, as GitHub markdown for a note: the launches and
the kernel time a token (means over the tokens), the time's share of the span and the time
of one launch. Then what the kernels took together, the gaps (between launches, and the host
between passes) and the span from the end of one pass to the end of the next.

A row is a kernel by its name, its template instances together (--instances: each alone).
--rows FILE folds kernels into named rows: a line "NAME: REGEX" a row, # comments; a kernel
goes to the first row whose regex is found in its name, and one that no row claims keeps a
row of its own, so that nothing is left out of the sum.

The span is under the profiler, which costs a few percent: the table says where the time
goes, and `rifosh generate` without it how much there is.
"""

import argparse
import csv
import re
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path


def short_name(kernel, instances):
    """moe_decode_kernel<rf_pairs::q5_0_pair, true> for the trace's "void (anonymous
    namespace)::moe_decode_kernel<rf_pairs::q5_0_pair, true>((anonymous namespace)::plan)";
    without the template arguments unless instances."""
    name = kernel.replace("(anonymous namespace)::", "")
    name = re.sub(r"^void ", "", name)
    depth = 0
    for i, c in enumerate(name):
        if c == "<":
            if depth == 0 and not instances:
                return name[:i]
            depth += 1
        elif c == ">":
            depth -= 1
        elif c == "(" and depth == 0:
            return name[:i]
    return name


def read_trace(path):
    """The launches in the order they started: (kernel name, start ns, end ns)."""
    launches = []
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            if row.get("Kind", "KERNEL_DISPATCH") != "KERNEL_DISPATCH":
                continue
            launches.append((row["Kernel_Name"], int(row["Start_Timestamp"]),
                             int(row["End_Timestamp"])))
    launches.sort(key=lambda launch: launch[1])
    return launches


def passes_of(launches, marker):
    """The launches of each pass: up to and with each launch of the marker kernel."""
    passes, current = [], []
    for launch in launches:
        current.append(launch)
        if marker.search(short_name(launch[0], True)):
            passes.append(current)
            current = []
    return passes


def read_rows(path):
    rows = []
    for number, line in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, colon, regex = line.rpartition(": ")
        if not colon:
            raise SystemExit(f"{path}:{number}: a row is NAME: REGEX")
        rows.append((name.strip(), re.compile(regex.strip())))
    return rows


def budget(launches, marker, tokens, rows, instances):
    """The table's rows [(name, launches a token, ms a token, us a launch)], in the order of
    their time, and the totals {tokens, launches, busy, gaps, span} (ms a token)."""
    passes = passes_of(launches, marker)
    if len(passes) < 2:
        raise SystemExit(f"budget: {len(passes)} passes end with a kernel matching "
                         f"'{marker.pattern}': a prompt's and one token's are the least")
    if tokens is None:
        tokens = len(passes) - 1
    if not 1 <= tokens < len(passes):
        raise SystemExit(f"budget: the trace has {len(passes)} passes; --tokens is 1 to "
                         f"{len(passes) - 1}")
    decode = passes[-tokens:]
    before = passes[-tokens - 1][-1][2]     # the end of the pass before the first
    count, time = defaultdict(int), defaultdict(int)
    for one in decode:
        for kernel, start, end in one:
            name = short_name(kernel, True)
            row = next((r for r, regex in rows if regex.search(name)),
                       short_name(kernel, instances))
            count[row] += 1
            time[row] += end - start
    span = decode[-1][-1][2] - before
    busy = sum(time.values())
    table = [(row, count[row] / tokens, time[row] / tokens / 1e6, time[row] / count[row] / 1e3)
             for row in sorted(time, key=lambda r: -time[r])]
    spans = [one[-1][2] - (decode[i - 1][-1][2] if i else before)
             for i, one in enumerate(decode)]
    totals = {"tokens": tokens, "launches": sum(count.values()) / tokens,
              "busy": busy / tokens / 1e6, "span": span / tokens / 1e6,
              "gaps": (span - busy) / tokens / 1e6,
              "least": min(spans) / 1e6, "most": max(spans) / 1e6}
    return table, totals


def print_table(table, totals, out=sys.stdout):
    span = totals["span"]
    print("| Kernels | Launches | ms | % | µs a launch |\n|---|---|---|---|---|", file=out)
    for name, launches, ms, each in table:
        print(f"| {name} | {launches:.4g} | {ms:.2f} | {ms / span:.1%} | {each:.1f} |", file=out)
    print(f"| **Kernels** | **{totals['launches']:.4g}** | **{totals['busy']:.2f}** | "
          f"{totals['busy'] / span:.1%} | |", file=out)
    print(f"| Gaps: between launches, and the host between passes | | {totals['gaps']:.2f} | "
          f"{totals['gaps'] / span:.1%} | "
          f"{totals['gaps'] / totals['launches'] * 1e3:.1f} |", file=out)
    print(f"| **Span, under the profiler** | | **{span:.2f}** | | |", file=out)
    print(f"\nA token: the mean of {totals['tokens']} decode passes, {totals['least']:.2f} to "
          f"{totals['most']:.2f} ms each; {1e3 / span:.1f} tok/s under the profiler.", file=out)


def take_trace(command, directory):
    done = subprocess.run(["rocprofv3", "--kernel-trace", "--output-format", "csv", "-d",
                           directory, "-o", "run", "--", *command],
                          capture_output=True, text=True, errors="replace")
    traces = sorted(Path(directory).rglob("*kernel_trace.csv"))
    if done.returncode != 0 or not traces:
        raise SystemExit(f"budget: rocprofv3 made no kernel trace of {' '.join(command)} "
                         f"(status {done.returncode}):\n{done.stderr[-2000:]}")
    # what the command said of its own speed, without the profiler's lines
    for line in (done.stdout + done.stderr).splitlines():
        if re.match(r"(prompt|decode|drafted): ", line.strip()):
            print(line.strip(), file=sys.stderr)
    return traces[0]


def main():
    argv = sys.argv[1:]
    command = []
    if "--" in argv:
        command = argv[argv.index("--") + 1:]
        argv = argv[:argv.index("--")]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 usage=__doc__.split("\n\n")[1].strip())
    ap.add_argument("--rows")
    ap.add_argument("--instances", action="store_true")
    ap.add_argument("--tokens", type=int)
    ap.add_argument("--marker", default=r"^argmax_final")
    ap.add_argument("trace", nargs="?")
    opts = ap.parse_args(argv)
    if bool(opts.trace) == bool(command):
        ap.error("a trace, or -- and the command to trace")
    rows = read_rows(opts.rows) if opts.rows else []
    marker = re.compile(opts.marker)
    if command:
        with tempfile.TemporaryDirectory() as directory:
            launches = read_trace(take_trace(command, directory))
    else:
        launches = read_trace(opts.trace)
    print_table(*budget(launches, marker, opts.tokens, rows, opts.instances))
    return 0


if __name__ == "__main__":
    sys.exit(main())

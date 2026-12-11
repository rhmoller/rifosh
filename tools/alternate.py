#!/usr/bin/env python3
"""Runs a benchmark of a base commit and of the tree in turns, and says what moved.

    tools/alternate.py [--base REV] [--rounds N] BENCH [ARG...]

    tools/alternate.py bench_moe                    the tree against HEAD, 4 rounds
    tools/alternate.py --base main bench_qwen4      a branch against main
    tools/alternate.py --rounds 8 bench_tier --reps 30

The machine drifts 4 to 9% between runs of unchanged code (notes/2026-12-04-test-overhead.md,
notes/2026-12-06-audit.md), more than most changes are worth, so one run of each says
nothing. Here a round is four runs, base tree tree base, and the next one tree base base
tree: drift over the minutes falls on both alike, and so does running first or last. A round's
value is the mean of its two runs. For each metric the benchmark reports (--json) it prints
the medians over the rounds, the change, the least and the most the tree was better by in a
round, and the noise: the most two runs of the same binary differed by within a round.
"better" or "worse" only if every round says so and the change is more than the noise;
identical binaries came out 0.2 to 0.7% apart in three rounds of two runs (2026-12-11).

The base is built in a worktree of its own (RIFOSH_BASE_TREE, default ../<repo>-base), in the
release preset; its build directory stays, so the next run builds only what changed. The tree
is built as it is, uncommitted changes included. Run on a quiet machine, with no server
holding the GPU. This measures; tools/bench.sh is what compares with bench/baseline.json.

Exits 0 when it has measured, whatever it found; 77 if the benchmark was skipped (no GPU).
"""

import argparse
import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def run(command, cwd, quiet=True):
    done = subprocess.run(command, cwd=cwd, text=True, errors="replace",
                          stdout=subprocess.PIPE if quiet else None,
                          stderr=subprocess.STDOUT if quiet else None)
    if done.returncode != 0:
        raise SystemExit(f"alternate: {' '.join(command)} failed in {cwd}:\n"
                         f"{(done.stdout or '')[-3000:]}")


def base_tree(rev):
    """A worktree at rev, detached. Its path and the commit."""
    commit = subprocess.run(["git", "rev-parse", "--verify", f"{rev}^{{commit}}"], cwd=ROOT,
                            capture_output=True, text=True)
    if commit.returncode != 0:
        raise SystemExit(f"alternate: {rev} is no commit")
    commit = commit.stdout.strip()
    tree = Path(os.environ.get("RIFOSH_BASE_TREE") or ROOT.parent / f"{ROOT.name}-base")
    if (tree / ".git").exists():
        run(["git", "checkout", "--detach", "--force", commit], tree)
    else:
        run(["git", "worktree", "add", "--detach", str(tree), commit], ROOT)
    return tree, commit


def build(tree, bench):
    run(["cmake", "--preset", "release"], tree)
    run(["cmake", "--build", "--preset", "release", "--target", bench], tree)
    binary = tree / "build" / "release" / "bench" / bench
    if not binary.is_file():
        raise SystemExit(f"alternate: {tree} builds no {bench}")
    return binary


def measure(binary, args):
    """The metrics of one run: name -> (value, unit, better)."""
    done = subprocess.run([str(binary), "--json", *args], capture_output=True, text=True,
                          errors="replace")
    if done.returncode == 77:
        print(f"alternate: {binary.name} skipped (no GPU)", file=sys.stderr)
        raise SystemExit(77)
    if done.returncode != 0:
        raise SystemExit(f"alternate: {binary} failed with status {done.returncode}:\n"
                         f"{done.stderr[-2000:]}")
    metrics = {}
    for line in done.stdout.splitlines():
        if line.strip():
            m = json.loads(line)
            metrics[m["name"]] = (float(m["value"]), m["unit"], m["better"])
    return metrics


def gain(base, tree, better):
    """How much better the tree's value is, as a fraction of the base's."""
    change = (tree - base) / base if base != 0 else 0.0
    return change if better == "higher" else -change


def apart(pair):
    """How far two runs of one binary are apart, as a fraction of their mean."""
    mean = (pair[0] + pair[1]) / 2
    return abs(pair[0] - pair[1]) / mean if mean != 0 else 0.0


def report(rounds, out=sys.stdout):
    """rounds: [(base runs, tree runs)], two runs' metrics each. Prints the table; the
    verdicts by metric."""
    runs = [r for pair in rounds for side in pair for r in side]
    names = [n for n in runs[0] if all(n in r for r in runs)]
    verdicts = {}
    width = max((len(n) for n in names), default=6)
    print(f"{'metric':<{width}}  {'base':>10}  {'tree':>10}  {'change':>7}  "
          f"{'rounds':>16}  {'noise':>6}", file=out)
    for name in names:
        _, unit, better = runs[0][name]
        base = [[r[name][0] for r in b] for b, _ in rounds]
        tree = [[r[name][0] for r in t] for _, t in rounds]
        base_means = [statistics.mean(pair) for pair in base]
        tree_means = [statistics.mean(pair) for pair in tree]
        gains = [gain(b, t, better) for b, t in zip(base_means, tree_means)]
        middle = gain(statistics.median(base_means), statistics.median(tree_means), better)
        noise = max(apart(pair) for pair in base + tree)
        agreed = min(gains) > 0 or max(gains) < 0
        verdict = "same" if not agreed or abs(middle) <= noise else \
            "better" if middle > 0 else "worse"
        verdicts[name] = verdict
        print(f"{name:<{width}}  {statistics.median(base_means):>10.2f}  "
              f"{statistics.median(tree_means):>10.2f}  {middle:>+7.1%}  "
              f"{min(gains):>+7.1%} ..{max(gains):>+6.1%}  {noise:>6.1%}  {verdict}  ({unit})",
              file=out)
    return verdicts


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], usage=__doc__.split(
        "\n\n")[1].strip())
    ap.add_argument("--base", default="HEAD")
    ap.add_argument("--rounds", type=int, default=4)
    ap.add_argument("bench")
    ap.add_argument("args", nargs=argparse.REMAINDER)
    opts = ap.parse_args()
    if opts.rounds < 1:
        raise SystemExit("alternate: at least one round")

    tree, commit = base_tree(opts.base)
    print(f"alternate: base {commit[:7]} in {tree}, against the tree; {opts.rounds} rounds of "
          f"{opts.bench} {' '.join(opts.args)}".rstrip(), file=sys.stderr)
    base_binary = build(tree, opts.bench)
    tree_binary = build(ROOT, opts.bench)

    rounds = []
    for i in range(opts.rounds):
        outer, inner = (base_binary, tree_binary) if i % 2 == 0 else (tree_binary, base_binary)
        first = measure(outer, opts.args)
        between = [measure(inner, opts.args), measure(inner, opts.args)]
        around = [first, measure(outer, opts.args)]
        rounds.append((around, between) if i % 2 == 0 else (between, around))
        print(f"  round {i + 1}/{opts.rounds}", file=sys.stderr)
    verdicts = report(rounds)
    moved = sorted(n for n, v in verdicts.items() if v != "same")
    print("change: the tree's median against the base's, positive is better. rounds: the "
          "least and the most the tree was better by in a round. noise: the most two runs of "
          "one binary were apart in a round.\n"
          f"{len(verdicts) - len(moved)} of {len(verdicts)} metrics the same"
          + ("; every round agrees, by more than the noise, on " + ", ".join(moved)
             if moved else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())

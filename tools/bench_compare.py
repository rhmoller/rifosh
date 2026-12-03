#!/usr/bin/env python3
"""Compare benchmark results with the stored baseline, or replace the baseline.

    bench_compare.py <baseline.json> <results.jsonl>            compare; exit 1 on regression
    bench_compare.py <baseline.json> <results.jsonl> --update   write results as the baseline

Each line of results.jsonl is one metric:
    {"name": "read.device", "value": 239.0, "unit": "GB/s", "better": "higher"}

A metric regresses when it is worse than its baseline by more than the tolerance stored in
the baseline file (a fraction, default 0.05). A metric missing from the results also fails,
so a benchmark that stops reporting cannot hide. New metrics and large improvements are
reported but do not fail; record them with --update.
"""

import json
import sys

DEFAULT_TOLERANCE = 0.05


def load_results(path):
    metrics = {}
    with open(path, encoding="utf-8") as lines:
        for number, line in enumerate(lines, 1):
            line = line.strip()
            if not line:
                continue
            entry = json.loads(line)
            name = entry["name"]
            if name in metrics:
                raise SystemExit(f"{path}:{number}: metric {name} reported twice")
            if entry["better"] not in ("higher", "lower"):
                raise SystemExit(f"{path}:{number}: 'better' must be 'higher' or 'lower'")
            metrics[name] = {
                "value": float(entry["value"]),
                "unit": entry["unit"],
                "better": entry["better"],
            }
    return metrics


def relative_change(metric, baseline):
    """Positive means better, as a fraction of the baseline value."""
    change = (metric["value"] - baseline["value"]) / baseline["value"]
    return change if baseline["better"] == "higher" else -change


def compare(baseline_doc, results):
    tolerance = baseline_doc.get("tolerance", DEFAULT_TOLERANCE)
    baseline = baseline_doc["metrics"]
    failed = False

    print(f"{'metric':<32} {'baseline':>12} {'now':>12} {'change':>8}")
    for name in sorted(baseline.keys() | results.keys()):
        base = baseline.get(name)
        now = results.get(name)
        if base is None:
            print(f"{name:<32} {'-':>12} {now['value']:>12.2f} {'new':>8}")
            continue
        if now is None:
            print(f"{name:<32} {base['value']:>12.2f} {'-':>12} {'MISSING':>8}")
            failed = True
            continue
        change = relative_change(now, base)
        verdict = ""
        if change < -tolerance:
            verdict = "  REGRESSION"
            failed = True
        elif change > tolerance:
            verdict = "  improved: consider --update"
        print(f"{name:<32} {base['value']:>12.2f} {now['value']:>12.2f} "
              f"{change * 100:>+7.1f}%{verdict}")

    print(f"\ntolerance {tolerance * 100:.0f}%: {'FAIL' if failed else 'ok'}")
    return not failed


def main(argv):
    args = [a for a in argv[1:] if a != "--update"]
    update = len(args) != len(argv) - 1
    if len(args) != 2:
        raise SystemExit(__doc__)
    baseline_path, results_path = args
    results = load_results(results_path)

    if update:
        try:
            with open(baseline_path, encoding="utf-8") as f:
                tolerance = json.load(f).get("tolerance", DEFAULT_TOLERANCE)
        except FileNotFoundError:
            tolerance = DEFAULT_TOLERANCE
        doc = {"tolerance": tolerance, "metrics": dict(sorted(results.items()))}
        with open(baseline_path, "w", encoding="utf-8") as f:
            json.dump(doc, f, indent=4)
            f.write("\n")
        print(f"wrote {len(results)} metrics to {baseline_path}")
        return 0

    with open(baseline_path, encoding="utf-8") as f:
        baseline_doc = json.load(f)
    return 0 if compare(baseline_doc, results) else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv))

#!/usr/bin/env python3
"""Header-aware incremental clang-tidy for HIP sources.

    tidy_hip.py <build_dir> <clang_tidy_exe> <config_file> <source_dir>

Reads <build_dir>/compile_commands.json for .hip translation units under <source_dir>,
asks Ninja (`ninja -t deps`) for the exact transitive header list of each compiled
.hip.o, hashes (.clang-tidy-hip, clang-tidy version, compile command, .hip + project
headers), and runs clang-tidy in parallel ONLY on files whose hash changed since the
last clean pass. Passing hashes are cached in <build_dir>/tidy-hip-cache.json.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
import subprocess
import sys


def parse_ninja_deps(build_dir: str, rel_outputs: list[str]) -> dict[str, list[str]]:
    """Return {rel_output: [dep_path, ...]} from a single `ninja -t deps` invocation."""
    if not rel_outputs:
        return {}
    proc = subprocess.run(
        ["ninja", "-C", build_dir, "-t", "deps", *rel_outputs],
        capture_output=True,
        text=True,
        check=False,
    )
    if proc.returncode != 0:
        return {}
    deps: dict[str, list[str]] = {}
    current: str | None = None
    for line in proc.stdout.splitlines():
        if not line:
            current = None
            continue
        if not line.startswith("    "):
            target, _, rest = line.partition(":")
            if "(VALID)" in rest:
                current = target.strip()
                deps[current] = []
            else:
                current = None
        elif current is not None:
            deps[current].append(line.strip())
    return deps


def file_digest(path: str, memo: dict[str, str | None]) -> str | None:
    if path in memo:
        return memo[path]
    try:
        with open(path, "rb") as f:
            d = hashlib.blake2b(f.read(), digest_size=16).hexdigest()
    except OSError:
        d = None
    memo[path] = d
    return d


def compute_tu_hash(
    source_dir: str,
    version_tag: bytes,
    config_bytes: bytes,
    entry: dict,
    dep_paths: list[str] | None,
    memo: dict[str, str | None],
) -> str | None:
    if not dep_paths:
        return None
    h = hashlib.blake2b(digest_size=16)
    h.update(version_tag + b"\0")
    h.update(config_bytes + b"\0")
    h.update(entry.get("command", "").encode() + b"\0")

    src_prefix = os.path.realpath(source_dir) + os.sep
    checked = set()
    candidates = [os.path.realpath(entry["file"])]
    for p in dep_paths:
        real = os.path.realpath(p)
        if real.startswith(src_prefix):
            candidates.append(real)
    for path in sorted(set(candidates)):
        if path in checked:
            continue
        checked.add(path)
        d = file_digest(path, memo)
        if d is None:
            return None
        h.update(path.encode() + b"\0" + d.encode() + b"\n")
    return h.hexdigest()


def run_one(clang_tidy: str, build_dir: str, config_file: str, hip_file: str) -> tuple[str, int, str]:
    proc = subprocess.run(
        [
            clang_tidy,
            f"-p={build_dir}",
            "-quiet",
            f"--config-file={config_file}",
            hip_file,
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    output = (proc.stdout + proc.stderr).strip()
    return hip_file, proc.returncode, output


def main() -> int:
    if len(sys.argv) != 5:
        print(__doc__, file=sys.stderr)
        return 2
    build_dir, clang_tidy, config_file, source_dir = sys.argv[1:5]
    build_dir = os.path.realpath(build_dir)
    source_dir = os.path.realpath(source_dir)

    db_path = os.path.join(build_dir, "compile_commands.json")
    try:
        with open(db_path) as f:
            db = json.load(f)
    except (OSError, ValueError) as exc:
        print(f"tidy-hip: cannot read {db_path}: {exc}", file=sys.stderr)
        return 1

    src_prefix = source_dir + os.sep
    hip_entries: dict[str, dict] = {}
    for entry in db:
        path = os.path.realpath(entry.get("file", ""))
        if path.endswith(".hip") and path.startswith(src_prefix):
            hip_entries[path] = entry

    if not hip_entries:
        return 0

    with open(config_file, "rb") as f:
        config_bytes = f.read()
    ver = subprocess.run([clang_tidy, "--version"], capture_output=True, text=True, check=False)
    version_tag = ver.stdout.strip().encode()

    rel_outputs: dict[str, str] = {}
    for path, entry in hip_entries.items():
        out = entry.get("output", "")
        if out:
            rel_outputs[path] = os.path.relpath(out, build_dir)
    deps_map = parse_ninja_deps(build_dir, list(rel_outputs.values()))

    cache_path = os.path.join(build_dir, "tidy-hip-cache.json")
    try:
        with open(cache_path) as f:
            cache = json.load(f)
        if not isinstance(cache, dict):
            cache = {}
    except (OSError, ValueError):
        cache = {}

    memo: dict[str, str | None] = {}
    to_run: list[tuple[str, str | None]] = []
    for path in sorted(hip_entries):
        rel = os.path.relpath(path, source_dir)
        rel_out = rel_outputs.get(path)
        dep_paths = deps_map.get(rel_out) if rel_out else None
        tu_hash = compute_tu_hash(
            source_dir, version_tag, config_bytes, hip_entries[path], dep_paths, memo
        )
        if tu_hash is not None and cache.get(rel) == tu_hash:
            continue
        to_run.append((path, tu_hash))

    total = len(hip_entries)
    if not to_run:
        print(f"tidy-hip: 0/{total} HIP files changed (cached)")
        return 0

    print(f"tidy-hip: checking {len(to_run)}/{total} HIP file(s) ({total - len(to_run)} cached)")
    failed = 0
    workers = min(len(to_run), os.cpu_count() or 4)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(run_one, clang_tidy, build_dir, config_file, path): (path, tu_hash)
            for path, tu_hash in to_run
        }
        for fut in as_completed(futures):
            path, tu_hash = futures[fut]
            rel = os.path.relpath(path, source_dir)
            _, rc, output = fut.result()
            if rc == 0:
                if tu_hash is not None:
                    cache[rel] = tu_hash
            else:
                failed += 1
                print(f"\n--- clang-tidy {rel} ---", file=sys.stderr)
                if output:
                    print(output, file=sys.stderr)

    tmp = cache_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(cache, f, indent=1, sort_keys=True)
    os.replace(tmp, cache_path)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""Which CTest tests of a preset need to run again, for tools/check.sh --changed.

    changed_tests.py select <preset> <state>         print a -R regex, or nothing if no test
    changed_tests.py record <state> <junit> <time>   remember the tests that passed

A test is selected unless it passed before with the same command and every input to it is
older than that pass. Its inputs are the files its command names: the test executable
(which Ninja relinks whenever anything compiled into it changes) and any file or source
directory among its arguments (the kernels' objects for kernels.no_scratch, the corpus for
the fuzz replays). A Python script among them counts with the scripts beside it and one
directory up, which it may import (tests/serving.py). Not tracked: the environment (RIFOSH_MODEL and friends) and the files a test
opens by a compiled-in path (tests/data), so after changing those run without --changed.

The state file is JSON: {test name: {"command": [...], "passed": unix time}}. "passed" is
when the build the test passed on had finished, so anything rebuilt later counts as newer.
"""

import json
import os
import re
import subprocess
import sys
import xml.etree.ElementTree as ET

# Directories walked for their newest file. A build tree is never walked.
MAX_WALK_FILES = 5000


def newest_mtime(path, build_root):
    try:
        st = os.stat(path)
    except OSError:
        return None
    newest = st.st_mtime
    if os.path.isdir(path):
        real = os.path.realpath(path)
        if real.startswith(build_root):
            return newest
        seen = 0
        for root, dirs, files in os.walk(real):
            dirs[:] = [d for d in dirs if not d.startswith(".") and d != "build"]
            for name in files:
                seen += 1
                if seen > MAX_WALK_FILES:
                    return newest
                try:
                    newest = max(newest, os.stat(os.path.join(root, name)).st_mtime)
                except OSError:
                    pass
    return newest


def newest_script(path):
    """The newest of the Python files beside a script and one directory up."""
    here = os.path.dirname(os.path.realpath(path))
    newest = None
    for directory in (here, os.path.dirname(here)):
        try:
            names = os.listdir(directory)
        except OSError:
            continue
        for name in names:
            if name.endswith(".py"):
                try:
                    mtime = os.stat(os.path.join(directory, name)).st_mtime
                except OSError:
                    continue
                newest = mtime if newest is None else max(newest, mtime)
    return newest


def load_state(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, ValueError):
        return {}


def select(preset, state_path):
    listing = subprocess.run(
        ["ctest", "--preset", preset, "--show-only=json-v1"],
        check=True, capture_output=True, text=True).stdout
    tests = json.loads(listing)["tests"]
    state = load_state(state_path)
    build_root = os.path.realpath(os.path.join("build", preset))

    chosen = []
    for test in tests:
        name, command = test["name"], test.get("command", [])
        before = state.get(name)
        if not before or before.get("command") != command:
            chosen.append(name)
            continue
        for arg in command:
            if not os.path.isabs(arg):
                continue
            mtime = newest_mtime(arg, build_root)
            if arg.endswith(".py") and mtime is not None:
                mtime = max(mtime, newest_script(arg) or mtime)
            if mtime is not None and mtime > before["passed"]:
                chosen.append(name)
                break

    if chosen:
        print("^(" + "|".join(re.escape(n) for n in chosen) + ")$")


def record(state_path, junit_path, built_at):
    state = load_state(state_path)
    try:
        cases = ET.parse(junit_path).getroot().iter("testcase")
    except (OSError, ET.ParseError):
        return
    commands = {}
    preset_dir = os.path.dirname(state_path)
    listing = subprocess.run(
        ["ctest", "--test-dir", preset_dir, "--show-only=json-v1"],
        check=True, capture_output=True, text=True).stdout
    for test in json.loads(listing)["tests"]:
        commands[test["name"]] = test.get("command", [])

    for case in cases:
        name = case.get("name")
        passed = case.get("status") == "run" and case.find("failure") is None \
            and case.find("skipped") is None
        if passed and name in commands:
            state[name] = {"command": commands[name], "passed": float(built_at)}
        else:
            state.pop(name, None)

    tmp = state_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=1, sort_keys=True)
    os.replace(tmp, state_path)


def main():
    if len(sys.argv) == 4 and sys.argv[1] == "select":
        select(sys.argv[2], sys.argv[3])
    elif len(sys.argv) == 5 and sys.argv[1] == "record":
        record(sys.argv[2], sys.argv[3], sys.argv[4])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()

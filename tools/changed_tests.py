#!/usr/bin/env python3
"""Content-addressed CTest selection for tools/check.sh --changed.

    changed_tests.py select <preset> <state> [--label L] [--exclude-label L] [--quiet]
    changed_tests.py explain <preset> <state> [--label L] [--exclude-label L]
    changed_tests.py record <state> <junit> [ignored_built_at]

A test is skipped when its exact semantic input fingerprint matches one of the last
MAX_HISTORY fingerprints that previously passed in this preset:
  - ELF executables (ET_EXEC / ET_DYN): BLAKE2b over all allocated non-NOBITS sections
    excluding .note.gnu.build-id. Static archive relinks that pull in the same object
    members, comment/format edits, and DWARF debug shifts produce identical hashes.
  - ELF relocatable objects (ET_REL, e.g. kernels.no_scratch and per-family server
    slices): allocated sections plus symbol/string/non-debug relocation tables.
  - test_server.<family>: hashes only the object files of `rifosh` that belong to shared
    code or that family (per tools/layers.py module boundaries), plus the Python scripts,
    so editing one model family never re-runs another family's server test.
  - Python scripts: hashed with sibling and parent-directory .py files they may import.
  - Other files and source directories (fuzz corpora, scripts): full content hash.

Not tracked: external model files pointed to by environment variables (RIFOSH_MODEL and
friends) and files opened by compiled-in path (tests/data); use --all after changing those.
"""

from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import sys
import xml.etree.ElementTree as ET

# Directories walked for content hashing. A build tree is never walked.
MAX_WALK_FILES = 5000
MAX_HISTORY = 16

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"

# ELF64 constants
ET_REL = 1
SHT_SYMTAB = 2
SHT_STRTAB = 3
SHT_RELA = 4
SHT_NOBITS = 8
SHT_REL = 9
SHF_ALLOC = 2

# Families isolated by tools/layers.py.
FAMILIES = ("inkling", "qwen4", "nemochonk", "muse")


def _elf_semantic_hash(data: bytes) -> str | None:
    """BLAKE2b hex digest of the semantically meaningful sections of a 64-bit LE ELF file."""
    if len(data) < 64 or data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        return None
    e_type, = struct.unpack_from("<H", data, 16)
    e_shoff, = struct.unpack_from("<Q", data, 40)
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from("<HHH", data, 58)
    if e_shoff == 0 or e_shnum == 0 or e_shentsize < 64 or e_shstrndx >= e_shnum:
        return None
    shstr_hdr = e_shoff + e_shstrndx * e_shentsize
    if shstr_hdr + 64 > len(data):
        return None
    str_off, str_sz = struct.unpack_from("<QQ", data, shstr_hdr + 24)
    shstrtab = data[str_off:str_off + str_sz]

    h = hashlib.blake2b(digest_size=16)
    h.update(struct.pack("<H", e_type))
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        if off + 64 > len(data):
            return None
        sh_name, sh_type, sh_flags, _sh_addr, sh_offset, sh_size = struct.unpack_from(
            "<IIQQQQ", data, off
        )
        end = shstrtab.find(b"\0", sh_name)
        name = shstrtab[sh_name:end] if end >= 0 else b""
        if e_type == ET_REL:
            if sh_type == SHT_NOBITS:
                continue
            if name.startswith((b".debug", b".rela.debug", b".rel.debug", b".note.", b".comment")):
                continue
            keep = bool(sh_flags & SHF_ALLOC) or sh_type in (SHT_SYMTAB, SHT_RELA, SHT_REL) or (
                sh_type == SHT_STRTAB and name == b".strtab"
            )
            if not keep:
                continue
        else:
            if not (sh_flags & SHF_ALLOC) or sh_type == SHT_NOBITS:
                continue
            if name == b".note.gnu.build-id":
                continue
        h.update(name + b"\0")
        h.update(struct.pack("<IQ", sh_type, sh_size))
        h.update(data[sh_offset:sh_offset + sh_size])
    return h.hexdigest()


class Hasher:
    """Memoized file/directory semantic hasher for one invocation."""

    def __init__(self, build_root: str):
        self.build_root = os.path.realpath(build_root)
        self._file_cache: dict[str, str | None] = {}
        self._dir_cache: dict[str, str | None] = {}
        self._py_cache: dict[str, str | None] = {}
        self._family_obj_cache: dict[str, str | None] = {}

    def file_hash(self, path: str) -> str | None:
        real = os.path.realpath(path)
        if real in self._file_cache:
            return self._file_cache[real]
        try:
            with open(real, "rb") as f:
                data = f.read()
        except OSError:
            self._file_cache[real] = None
            return None
        digest = _elf_semantic_hash(data)
        if digest is None:
            digest = hashlib.blake2b(data, digest_size=16).hexdigest()
        self._file_cache[real] = digest
        return digest

    def warm_files(self, paths: list[str]) -> None:
        unique = []
        seen = set()
        for p in paths:
            real = os.path.realpath(p)
            if real not in self._file_cache and real not in seen and os.path.isfile(real):
                seen.add(real)
                unique.append(real)
        if len(unique) <= 4:
            for p in unique:
                self.file_hash(p)
            return
        with ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as pool:
            for p, d in zip(unique, pool.map(self._compute_one, unique)):
                self._file_cache[p] = d

    @staticmethod
    def _compute_one(real: str) -> str | None:
        try:
            with open(real, "rb") as f:
                data = f.read()
        except OSError:
            return None
        digest = _elf_semantic_hash(data)
        return digest if digest is not None else hashlib.blake2b(data, digest_size=16).hexdigest()

    def py_bundle_hash(self, path: str) -> str | None:
        real = os.path.realpath(path)
        if real in self._py_cache:
            return self._py_cache[real]
        here = os.path.dirname(real)
        py_files = set()
        if os.path.isfile(real):
            py_files.add(real)
        for directory in (here, os.path.dirname(here)):
            try:
                names = os.listdir(directory)
            except OSError:
                continue
            for name in names:
                if name.endswith(".py"):
                    py_files.add(os.path.realpath(os.path.join(directory, name)))
        ordered = sorted(py_files)
        self.warm_files(ordered)
        h = hashlib.blake2b(digest_size=16)
        for p in ordered:
            d = self.file_hash(p)
            if d is not None:
                h.update(p.encode() + b"\0" + d.encode() + b"\n")
        digest = h.hexdigest()
        self._py_cache[real] = digest
        return digest

    def dir_hash(self, path: str) -> str | None:
        real = os.path.realpath(path)
        if real in self._dir_cache:
            return self._dir_cache[real]
        if real.startswith(self.build_root):
            self._dir_cache[real] = None
            return None
        files: list[str] = []
        for root, dirs, names in os.walk(real):
            dirs[:] = sorted(d for d in dirs if not d.startswith(".") and d != "build")
            for name in sorted(names):
                files.append(os.path.join(root, name))
                if len(files) >= MAX_WALK_FILES:
                    break
            if len(files) >= MAX_WALK_FILES:
                break
        self.warm_files(files)
        h = hashlib.blake2b(digest_size=16)
        for fpath in files:
            rel = os.path.relpath(fpath, real)
            d = self.file_hash(fpath)
            if d is not None:
                h.update(rel.encode() + b"\0" + d.encode() + b"\n")
        digest = h.hexdigest()
        self._dir_cache[real] = digest
        return digest

    def family_server_objects_hash(self, family: str) -> str | None:
        """Hash every .o linked into `rifosh` except objects exclusive to the other families."""
        if family in self._family_obj_cache:
            return self._family_obj_cache[family]
        others = [f for f in FAMILIES if f != family]
        obj_roots = [
            os.path.join(self.build_root, "src", "CMakeFiles", "rifosh.dir"),
            os.path.join(self.build_root, "src", "CMakeFiles", "rifosh_core.dir"),
            os.path.join(self.build_root, "src", "CMakeFiles", "rifosh_gpu.dir"),
            os.path.join(self.build_root, "third_party"),
        ]
        objs: list[str] = []
        for root in obj_roots:
            if not os.path.isdir(root):
                continue
            for dirpath, _dirs, names in os.walk(root):
                for name in names:
                    if not name.endswith(".o"):
                        continue
                    rel = os.path.relpath(os.path.join(dirpath, name), root).replace("\\", "/")
                    if _object_is_other_family(rel, others):
                        continue
                    objs.append(os.path.join(dirpath, name))
        if not objs:
            self._family_obj_cache[family] = None
            return None
        objs.sort()
        self.warm_files(objs)
        h = hashlib.blake2b(digest_size=16)
        for obj in objs:
            rel = os.path.relpath(obj, self.build_root)
            d = self.file_hash(obj)
            if d is not None:
                h.update(rel.encode() + b"\0" + d.encode() + b"\n")
        digest = h.hexdigest()
        self._family_obj_cache[family] = digest
        return digest


def _object_is_other_family(rel: str, others: list[str]) -> bool:
    """True when a CMake object path under src/ belongs solely to one of `others`."""
    base = os.path.basename(rel)
    for fam in others:
        if (
            base.startswith(f"rf_{fam}")
            or base.startswith(f"rf_engine_{fam}.")
            or base.startswith(f"rf_chat_{fam}.")
            or rel.startswith(f"kernels/{fam}")
        ):
            return True
    return False


def test_labels(test: dict) -> set[str]:
    for prop in test.get("properties", []):
        if prop.get("name") == "LABELS":
            val = prop.get("value", [])
            return set(val) if isinstance(val, list) else {str(val)}
    return set()


def list_tests(preset: str | None, preset_dir: str | None,
               include_label: str | None = None,
               exclude_label: str | None = None) -> list[dict]:
    cmd = ["ctest"]
    if preset is not None:
        cmd += ["--preset", preset]
    else:
        cmd += ["--test-dir", preset_dir]
    if include_label:
        cmd += ["-L", include_label]
    if exclude_label:
        cmd += ["-LE", exclude_label]
    cmd += ["--show-only=json-v1"]
    listing = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout
    return json.loads(listing)["tests"]


def fingerprint_test(test: dict, hasher: Hasher) -> str:
    name = test["name"]
    command = test.get("command", [])
    h = hashlib.blake2b(digest_size=16)
    h.update(json.dumps(command).encode() + b"\n")

    server_family = None
    if name.startswith("test_server."):
        cand = name.split(".", 1)[1]
        if cand in FAMILIES:
            server_family = cand

    for arg in command:
        if not os.path.isabs(arg):
            continue
        if server_family is not None and os.path.basename(arg) == "rifosh":
            fam_hash = hasher.family_server_objects_hash(server_family)
            if fam_hash is not None:
                h.update(f"server_family:{server_family}:{fam_hash}\n".encode())
                continue
        if os.path.isdir(arg):
            d = hasher.dir_hash(arg)
            if d is not None:
                h.update(f"dir:{arg}:{d}\n".encode())
        elif arg.endswith(".py"):
            d = hasher.py_bundle_hash(arg)
            if d is not None:
                h.update(f"py:{arg}:{d}\n".encode())
        elif os.path.isfile(arg):
            d = hasher.file_hash(arg)
            if d is not None:
                h.update(f"file:{arg}:{d}\n".encode())
    return h.hexdigest()


def prewarm(tests: list[dict], hasher: Hasher) -> None:
    files = []
    for test in tests:
        for arg in test.get("command", []):
            if os.path.isabs(arg) and os.path.isfile(arg):
                files.append(arg)
    hasher.warm_files(files)


def load_state(path: str) -> dict:
    try:
        with open(path) as f:
            data = json.load(f)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def select(preset: str, state_path: str, include_label: str | None,
           exclude_label: str | None, quiet: bool, explain: bool) -> None:
    tests = list_tests(preset, None, include_label, exclude_label)
    state = load_state(state_path)
    hasher = Hasher(os.path.join("build", preset))
    prewarm(tests, hasher)

    chosen: list[tuple[str, str]] = []
    for test in tests:
        name = test["name"]
        command = test.get("command", [])
        fp = fingerprint_test(test, hasher)
        before = state.get(name)
        if not before:
            chosen.append((name, "never passed"))
        elif before.get("command") != command:
            chosen.append((name, "command changed"))
        elif fp not in before.get("hashes", []):
            chosen.append((name, "content changed"))

    if explain:
        print(f"{preset}: {len(chosen)} of {len(tests)} tests selected "
              f"({len(tests) - len(chosen)} unchanged by content hash)")
        for name, reason in chosen:
            print(f"  {name}: {reason}")
        return

    if not quiet:
        skipped = len(tests) - len(chosen)
        print(f"  [{preset}] {len(chosen)}/{len(tests)} tests selected "
              f"({skipped} unchanged by content hash)", file=sys.stderr)

    if chosen:
        print("^(" + "|".join(re.escape(name) for name, _ in chosen) + ")$")


def record(state_path: str, junit_path: str) -> None:
    state = load_state(state_path)
    try:
        cases = list(ET.parse(junit_path).getroot().iter("testcase"))
    except (OSError, ET.ParseError):
        return
    if not cases:
        return
    preset_dir = os.path.dirname(state_path)
    tests = {t["name"]: t for t in list_tests(None, preset_dir)}
    hasher = Hasher(preset_dir)

    passed_tests = []
    for case in cases:
        name = case.get("name")
        passed = (
            case.get("status") == "run"
            and case.find("failure") is None
            and case.find("skipped") is None
        )
        if passed and name in tests:
            passed_tests.append(tests[name])
        elif not passed and name in state:
            # Keep older hashes intact for other branches; only remove current failing hash.
            if name in tests:
                fp = fingerprint_test(tests[name], hasher)
                hashes = [h for h in state[name].get("hashes", []) if h != fp]
                if hashes:
                    state[name]["hashes"] = hashes
                else:
                    state.pop(name, None)

    prewarm(passed_tests, hasher)
    for test in passed_tests:
        name = test["name"]
        fp = fingerprint_test(test, hasher)
        entry = state.get(name, {})
        prev = entry.get("hashes", []) if entry.get("command") == test.get("command", []) else []
        hashes = [h for h in prev if h != fp]
        hashes.append(fp)
        state[name] = {"command": test.get("command", []), "hashes": hashes[-MAX_HISTORY:]}

    os.makedirs(preset_dir, exist_ok=True)
    tmp = state_path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=1, sort_keys=True)
    os.replace(tmp, state_path)


def parse_opts(args: list[str]) -> tuple[str | None, str | None, bool]:
    include_label = None
    exclude_label = None
    quiet = False
    i = 0
    while i < len(args):
        if args[i] == "--label" and i + 1 < len(args):
            include_label = args[i + 1]
            i += 2
        elif args[i] == "--exclude-label" and i + 1 < len(args):
            exclude_label = args[i + 1]
            i += 2
        elif args[i] == "--quiet":
            quiet = True
            i += 1
        else:
            sys.exit(f"unknown option: {args[i]}")
    return include_label, exclude_label, quiet


def main() -> None:
    if len(sys.argv) >= 4 and sys.argv[1] in ("select", "explain"):
        include_label, exclude_label, quiet = parse_opts(sys.argv[4:])
        select(
            sys.argv[2],
            sys.argv[3],
            include_label,
            exclude_label,
            quiet,
            explain=(sys.argv[1] == "explain"),
        )
    elif len(sys.argv) in (4, 5) and sys.argv[1] == "record":
        record(sys.argv[2], sys.argv[3])
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Finds the engine's exports that nothing else in the engine calls.

Reads the symbols of a configured build's objects (nm), the objects Ninja builds now, so no
stale object counts. An external symbol defined in one object of src/ and referenced by no
other object of src/ is either dead, used only by tests, benchmarks or fuzz targets, or used
only in its own file. Each must go (deleted, or made static) or be listed in KEPT below with
why it stays. A ratchet: a new one fails, and so does a KEPT entry that has since been used
or removed, so that its line goes.

    tools/exports.py [BUILD_DIR]      # default build/release

The audit of 2026-12-06 did this by hand ("The exports only tests call",
notes/2026-12-06-audit.md); this is that check, kept.
"""

import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# Exports that stay though no other file of src/ uses them: name -> why.
REFERENCE = "a reference that a fused kernel is defined by and tested against (the audit)"
ONE_EXPERT = "one output per expert, as llama.cpp's golden activations are (the audit)"
SINGLE = ("the one-token or one-pass form, which the model tests hold to the golden dumps "
          "and the batched path to; the engine runs batches")
BENCH = "for benchmarks and tests: puts a pass at a position or attention mode at will"
SEAM = "parses from memory, for the fuzz targets and tests; the engine reads files"
CODEC = ("the block codec rf_dequantize_row and rf_matvec_ref are built on, and the CPU "
         "reference the GPU tests dequantize their weights with")
UNIT = "part of a small module's interface that its unit test calls directly"
NEMOCHONK = ("NemoChonk's passes of several tokens, which its golden test holds to the "
             "one-token pass (a batch's bits, a prefill's bound); the engine runs tokens and "
             "prompts (rf_nemochonk_forward_prompt)")
VISION_PHASE2 = ("shared vision encoder kernel for the three models' ViTs (Phases 3-5); "
                 "tested in test_vision_ops and benchmarked in bench_vision")
KEPT = {
    "rf_dequantize": CODEC,
    "rf_inkling_clip": REFERENCE,
    "rf_inkling_tier_rotate": REFERENCE,
    "rf_situ": REFERENCE,
    "rf_ggml_round_input": REFERENCE,
    "rf_moe_matvec_sum_ref": REFERENCE,
    "rf_moe_matvec_q8_0": ONE_EXPERT,
    "rf_moe_matvec_q5_0": ONE_EXPERT,
    "rf_inkling_forward_token": SINGLE,
    "rf_qwen4_forward_token": SINGLE,
    "rf_qwen4_forward_prefill": SINGLE,
    "rf_nemochonk_forward_prefill": NEMOCHONK,
    "rf_inkling_forward_seek": BENCH,
    "rf_inkling_draft_seek": BENCH,
    "rf_inkling_forward_set_tier_top": BENCH,
    "rf_inkling_forward_set_tier_tail": BENCH,
    "rf_gpu_available": "tests and benchmarks skip without a GPU; the engine fails to load",
    "rf_gguf_parse": SEAM,
    "rf_serve_connection": ("the server on a connection that is already there, for the fuzz "
                            "target (a socket pair); rf_serve listens and polls many"),
    "rf_loader_data_size": UNIT,
    "rf_cursor_read_u8": UNIT,
    "rf_http_reason": UNIT,
    "rf_json_string": UNIT,
    "rf_sampler_uniform": UNIT,
    "rf_round_bf16": UNIT,
    "rf_byte_level_decode": UNIT,
    "rf_spec_backoff_ask": UNIT,
    "rf_spec_backoff_made": UNIT,
    "rf_image_prep": ("vision image preprocessing for the three models' encoders (Phases 3-5); "
                      "tested against llama.cpp's inp_raw in Phase 1"),
    "rf_image_f32_free": ("frees rf_image_prep's output (Phases 3-5); tested in Phase 1"),
    "rf_vision_attention": VISION_PHASE2,
    "rf_vision_im2col_f16": VISION_PHASE2,
    "rf_vision_rms_norm": VISION_PHASE2,
    "rf_layer_norm": VISION_PHASE2,
    "rf_gelu_tanh": VISION_PHASE2,
    "rf_gelu_erf": VISION_PHASE2,
    "rf_swiglu": VISION_PHASE2,
    "rf_layer_scale_add": VISION_PHASE2,
    "rf_rope_2d": VISION_PHASE2,
}

# Symbols the toolchain makes, not the source.
IGNORED_PREFIXES = ("__hip_cuid_", "DW.ref.", "__hip_", "__dso_handle")


def objects(build):
    out = subprocess.run(["ninja", "-C", str(build), "-t", "targets", "all"],
                         capture_output=True, text=True, check=True).stdout
    return sorted({line.split(":")[0] for line in out.splitlines()
                   if line.split(":")[0].endswith(".o")})


def symbols(build, obj):
    """(defined, undefined) external symbol names of one object."""
    out = subprocess.run(["nm", "-g", "-P", str(build / obj)],
                         capture_output=True, text=True, check=True).stdout
    defined, undefined = set(), set()
    for line in out.splitlines():
        name, kind = line.split()[:2]
        if name.startswith(IGNORED_PREFIXES):
            continue
        (undefined if kind in "Uw" else defined).add(name)
    return defined, undefined


def source_of(obj):
    """src/rf_x.c for src/CMakeFiles/target.dir/rf_x.c.o."""
    parts = Path(obj).parts
    rel = Path(*parts[parts.index("CMakeFiles") + 2:])
    return (Path(parts[0]) / rel.with_suffix("")).as_posix()


def main():
    if len(sys.argv) > 2 or sys.argv[1:2] in (["-h"], ["--help"]):
        print(__doc__.strip(), file=sys.stderr)
        return 2
    build = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "build" / "release"
    if not (build / "build.ninja").is_file():
        print(f"exports: {build} is not a configured build", file=sys.stderr)
        return 2

    owner = {}                  # symbol -> src file defining it
    engine_users = defaultdict(set)
    other_users = defaultdict(set)
    for obj in objects(build):
        if not (build / obj).is_file():
            print(f"exports: {obj} is not built; build first", file=sys.stderr)
            return 2
        defined, undefined = symbols(build, obj)
        src = source_of(obj)
        in_engine = src.startswith("src/")
        for name in defined if in_engine else ():
            owner[name] = src
        for name in undefined:
            (engine_users if in_engine else other_users)[name].add(src)

    errors = []
    for name, src in sorted(owner.items(), key=lambda kv: (kv[1], kv[0])):
        if name == "main" or engine_users[name] - {src}:
            if name in KEPT:
                errors.append(f"{name}: in KEPT, but {src} is no longer its only user in "
                              "src/; delete its line (tools/exports.py)")
            continue
        if name in KEPT:
            continue
        users = sorted(other_users[name])
        where = ("used only by " + ", ".join(users)) if users else \
            "used by nothing outside it: make it static, or delete it"
        errors.append(f"{src}: {name}: no other file of src/ uses it; {where}")
    for name in sorted(set(KEPT) - set(owner)):
        errors.append(f"{name}: in KEPT but no longer defined; delete its line")

    for e in errors:
        print(e)
    if errors:
        print(f"exports: {len(errors)} export(s) that only tests or their own file use, "
              "or stale KEPT lines", file=sys.stderr)
        return 1
    print(f"exports: {len(owner)} exports of src/, each used across files or kept")
    return 0


if __name__ == "__main__":
    sys.exit(main())

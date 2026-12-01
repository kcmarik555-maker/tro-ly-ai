#!/usr/bin/env python3
"""Fail-closed source checks for a dedicated Face Swap MediaTek/ncnn build.

Run from the repository root:
  python3 tools/check_face_swap_mediatek_source.py path/to/facefusion-mobile/work/android

This checks a few architectural invariants only. It is not a C++ parser and
cannot prove that all QNN references are correctly guarded.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

REQUIRED_FILES = {
    "cmake": "app/src/main/cpp/CMakeLists.txt",
    "dispatcher": "app/src/main/cpp/ffnn.cpp",
    "jni": "app/src/main/cpp/ffjni.cpp",
    "backend": "app/src/main/cpp/ffnn_ncnn.cpp",
    "seam": "app/src/main/cpp/ffnn.h",
    "stager": "stage_ncnn.sh",
}

REQUIRED_MARKERS = {
    "cmake": ("FF_MEDIATEK_ONLY", "FF_NCNN"),
    "dispatcher": ("FF_MEDIATEK_ONLY",),
    "jni": ("FF_MEDIATEK_ONLY",),
    "backend": ("FFNN_HAVE_NCNN", "ncnnInit", "ncnnOpen", "ncnnExecute",
                '#include "net.h"', "load_param", "load_model",
                "create_extractor", ".input(", ".extract("),
    "seam": ("enum class Backend", "enum class Placement"),
    "stager": ("libncnn.a", "STAGED.txt"),
}

# These are forbidden as unconditional build inputs in a MediaTek-only build.
QNN_SOURCE_NAMES = ("ffqnn.cpp", "ffnn_qnn.cpp")
QNN_HEADER = re.compile(r'^\s*#\s*include\s*[<"]ffqnn\.h[>"]', re.MULTILINE)


def read(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except OSError as exc:
        raise RuntimeError(f"cannot read {path}: {exc}") from exc


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("android_dir", type=Path, help="upstream work/android directory")
    args = parser.parse_args()

    contents: dict[str, str] = {}
    failures: list[str] = []
    for key, rel in REQUIRED_FILES.items():
        path = args.android_dir / rel
        if not path.is_file():
            failures.append(f"Missing required source file: {path}")
            continue
        contents[key] = read(path)
        for marker in REQUIRED_MARKERS[key]:
            if marker not in contents[key]:
                failures.append(f"{rel}: missing required MediaTek build marker {marker}")

    cmake = contents.get("cmake", "")
    # Confirm QNN source names occur only in a guarded/conditional context is beyond
    # regex's reliability. Instead require an explicit MediaTek-specific exclusion
    # list/comment marker and flag any direct unconditional add_library declaration.
    if cmake and "FF_MEDIATEK_ONLY" in cmake:
        for name in QNN_SOURCE_NAMES:
            if name in cmake and not re.search(
                r"if\s*\(\s*NOT\s+FF_MEDIATEK_ONLY\s*\).*?"
                + re.escape(name),
                cmake,
                re.DOTALL,
            ):
                failures.append(
                    f"CMake: {name} appears without a recognizable "
                    "if(NOT FF_MEDIATEK_ONLY) guard; review source-list condition manually"
                )

    dispatcher = contents.get("dispatcher", "")
    if dispatcher:
        if QNN_HEADER.search(dispatcher) and "FF_MEDIATEK_ONLY" not in dispatcher:
            failures.append("ffnn.cpp: QNN header include is not visibly covered by a MediaTek guard")
        if "Backend::Auto" in dispatcher and "FF_MEDIATEK_ONLY" not in dispatcher:
            failures.append("ffnn.cpp: no MediaTek-specific deterministic backend path found")

    backend = contents.get("backend", "")
    if backend:
        for symbol in ("ncnnInit", "ncnnOpen", "ncnnExecute", "ncnnDeviceInfo"):
            if symbol not in backend:
                failures.append(f"ffnn_ncnn.cpp: expected backend symbol {symbol} not found")

    seam = contents.get("seam", "")
    if seam and ("enum class Backend" not in seam or "enum class Placement" not in seam):
        failures.append("ffnn.h: expected backend/placement seam declarations not found")

    stager = contents.get("stager", "")
    if stager and ("libncnn.a" not in stager or "STAGED.txt" not in stager):
        failures.append("stage_ncnn.sh: expected archive staging and provenance recording not found")

    jni = contents.get("jni", "")
    if jni:
        if QNN_HEADER.search(jni) and "FF_MEDIATEK_ONLY" not in jni:
            failures.append("ffjni.cpp: QNN header include is not visibly covered by a MediaTek guard")
        for symbol in ("probeTier", "probeTierChain", "probeFp16", "probeDeviceInfo"):
            if f"NativePipe_{symbol}" not in jni:
                failures.append(f"ffjni.cpp: expected JNI method {symbol} not found; verify API surface")

    if failures:
        print("FAIL: MediaTek-only source checks need attention:")
        for failure in failures:
            print(f"  - {failure}")
        print("\nThese are static heuristics; review the CMake preprocessor paths and link map manually.")
        return 1

    print("PASS: MediaTek markers, ncnn backend/seam, and staging helper surfaces were found.")
    print("WARNING: this heuristic is not a C++ parser, compile test, link test, or security audit.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

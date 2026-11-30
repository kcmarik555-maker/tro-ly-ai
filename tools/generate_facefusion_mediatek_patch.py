#!/usr/bin/env python3
"""Generate a unified patch from reviewed MediaTek reference files.

Run from the tro-ly-ai repository:
  python3 tools/generate_facefusion_mediatek_patch.py \
    --upstream /path/to/facefusion-mobile \
    --output /tmp/facefusion-mediatek.patch

The upstream checkout must be exactly the pinned commit. This script only generates
a patch; it does not apply it, compile native code, or validate the resulting APK.
"""
from __future__ import annotations

import argparse
import difflib
import subprocess
import sys
from pathlib import Path

PINNED_COMMIT = "afe1467e4c50c05c401283caedd3795d9d2d88d1"

# Git blob IDs captured from the pinned upstream tree. These prevent accidentally
# generating a patch against a different source revision with a coincidentally
# matching commit label or modified working tree.
FILES = (
    (
        "work/android/app/src/main/cpp/ffnn.cpp",
        "patches/face-swap-dimensity1200/reference/ffnn.cpp.mediatek-reference.v2.cpp",
        "b9fbbb615dbc4487cba67bc9d06917c7c0eda954",
    ),
    (
        "work/android/app/src/main/cpp/ffjni.cpp",
        "patches/facefusion-mobile/reference/ffjni.cpp.mediatek-reference.cpp",
        "61062fd7f0f4e3de37cbea4b88cd8fd92ab2d7d3",
    ),
    (
        "work/android/app/src/main/cpp/CMakeLists.txt",
        "patches/facefusion-mobile/reference/CMakeLists.txt.mediatek-reference.v3.txt",
        "d5040276914116d3daf976ac684326978d066a1d",
    ),
    (
        "work/android/app/build.gradle.kts",
        "patches/facefusion-mobile/reference/build.gradle.kts.mediatek-reference.v2.txt",
        "53fd9690917fdc3d7dc6c9f43d8f77cdfc11aa74",
    ),
    (
        "work/android/app/src/main/java/com/facefusion/mobile/ModelPaths.kt",
        "patches/facefusion-mobile/reference/ModelPaths.kt.mediatek-reference.txt",
        "247572f667ccc5f067338030a020f05d91046654",
    ),
)


def git_output(root: Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(root), *args],
        check=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    return result.stdout.strip()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True, type=Path,
                        help="path to the FaceFusion Mobile Git checkout")
    parser.add_argument("--output", required=True, type=Path,
                        help="where to write the generated unified patch")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parents[1]
    upstream = args.upstream.resolve()
    if not (upstream / ".git").exists():
        print(f"error: not a Git checkout: {upstream}", file=sys.stderr)
        return 2

    head = git_output(upstream, "rev-parse", "HEAD")
    if head != PINNED_COMMIT:
        print(
            f"error: upstream HEAD is {head}, expected pinned {PINNED_COMMIT}",
            file=sys.stderr,
        )
        return 2

    chunks: list[str] = []
    for target, reference, expected_blob in FILES:
        source_path = upstream / target
        reference_path = repo_root / reference
        if not source_path.is_file() or not reference_path.is_file():
            print(f"error: missing source/reference: {target} / {reference}",
                  file=sys.stderr)
            return 2

        actual_blob = git_output(upstream, "rev-parse", f"HEAD:{target}")
        if actual_blob != expected_blob:
            print(
                f"error: HEAD blob differs from pinned source: {target}\n"
                f"  expected {expected_blob}\n  actual   {actual_blob}",
                file=sys.stderr,
            )
            return 2
        dirty = git_output(upstream, "status", "--porcelain", "--", target)
        if dirty:
            print(
                f"error: source has local modifications: {target}\n{dirty}",
                file=sys.stderr,
            )
            return 2

        before = source_path.read_text(encoding="utf-8").splitlines(keepends=True)
        after = reference_path.read_text(encoding="utf-8").splitlines(keepends=True)
        diff = list(difflib.unified_diff(
            before,
            after,
            fromfile=f"a/{target}",
            tofile=f"b/{target}",
            n=3,
        ))
        if diff:
            chunks.extend(diff)
            if not chunks[-1].endswith("\n"):
                chunks[-1] += "\n"

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(chunks), encoding="utf-8")
    print(f"Wrote {args.output} from {len(FILES)} pinned source files.")
    print("This is an unapplied patch; review it before running git apply.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

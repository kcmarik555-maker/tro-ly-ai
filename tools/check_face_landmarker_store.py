#!/usr/bin/env python3
"""Static security contract checks for the Android Face Landmarker downloader.

These checks are intentionally narrow source heuristics, not a Kotlin parser or
proof of runtime/network safety. Run from the repository root.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

REQUIRED = (
    "instanceFollowRedirects = false",
    "MAX_REDIRECTS = 3",
    "ALLOWED_HOST = \"storage.googleapis.com\"",
    "validateDownloadUrl(currentUrl)",
    "validateDownloadUrl(nextUrl)",
    "StandardCopyOption.ATOMIC_MOVE",
    "StandardCopyOption.REPLACE_EXISTING",
    "MessageDigest.getInstance(\"SHA-256\")",
    "EXPECTED_BYTES",
    "temp.delete()",
)
FORBIDDEN = (
    "instanceFollowRedirects = true",
    "setInstanceFollowRedirects(true)",
)

def validate(source: str) -> list[str]:
    failures = [f"missing required safety marker: {marker}" for marker in REQUIRED if marker not in source]
    failures.extend(f"unsafe redirect behavior marker: {marker}" for marker in FORBIDDEN if marker in source)
    if "modelFile.delete()" in source:
        failures.append("must not delete the existing verified model before atomic replacement")
    if "File.createTempFile(" not in source:
        failures.append("download must use a unique temporary file")
    return failures

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path,
                        default=Path("app/src/main/java/vn/trolyai/app/FaceLandmarkerModelStore.kt"))
    args = parser.parse_args()
    try:
        source = args.source.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"FAIL: cannot read Kotlin source: {exc}")
        return 1
    failures = validate(source)
    if failures:
        print("FAIL: Face Landmarker downloader security contract:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("PASS: redirect allowlist, bounded redirects, hash/size checks, unique staging and atomic replacement markers found.")
    print("WARNING: static source checks do not execute HTTP behavior or prove platform filesystem semantics.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

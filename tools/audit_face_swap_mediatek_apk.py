#!/usr/bin/env python3
"""Static release gate for the Face Swap MediaTek APK.

This is a narrow packaging check, not a malware scanner. It detects known
Qualcomm/QNN/Hexagon artifacts that must not ship in the MediaTek-only build.
It does not prove that an APK is benign or that its native code is correct.
"""
from __future__ import annotations

import argparse
import sys
import zipfile
from pathlib import PurePosixPath

# Match path components and filenames case-insensitively. Keep this list
# conservative: these names identify Qualcomm runtime/firmware components.
FORBIDDEN_TOKENS = (
    "qnn",
    "hexagon",
    "libadsprpc",
    "libcdsprpc",
    "libhta",
    "libdsp",
    "adsp",
    "cdsp",
    "skel",
    "skeleton",
    "qurt",
)

NATIVE_SUFFIXES = (".so", ".dll", ".dylib")


def inspect_apk(apk_path: str) -> tuple[list[str], list[str]]:
    findings: list[str] = []
    native_entries: list[str] = []
    with zipfile.ZipFile(apk_path) as apk:
        for info in apk.infolist():
            if info.is_dir():
                continue
            name = str(PurePosixPath(info.filename)).lower()
            basename = PurePosixPath(name).name

            if any(token in name for token in FORBIDDEN_TOKENS):
                findings.append(f"Forbidden Qualcomm/QNN-related artifact: {info.filename}")

            if "/lib/" in f"/{name}" and basename.endswith(NATIVE_SUFFIXES):
                native_entries.append(info.filename)

    return findings, sorted(native_entries)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("apk", help="APK file to inspect")
    parser.add_argument(
        "--require-native",
        action="store_true",
        help="fail if no native shared libraries are packaged",
    )
    args = parser.parse_args()

    try:
        findings, native_entries = inspect_apk(args.apk)
    except (OSError, zipfile.BadZipFile) as exc:
        print(f"ERROR: cannot read APK: {exc}", file=sys.stderr)
        return 2

    print("Native libraries packaged:")
    if native_entries:
        for entry in native_entries:
            print(f"  {entry}")
    else:
        print("  (none)")

    if args.require_native and not native_entries:
        findings.append("No native shared libraries found; expected the Face Swap native engine.")

    if findings:
        print("\nFAIL: packaging checks found forbidden or missing artifacts:")
        for item in findings:
            print(f"  - {item}")
        return 1

    print("\nPASS: no known QNN/Qualcomm packaging artifacts detected.")
    print("NOTE: this is not a malware scan, source audit, signature check, or runtime test.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Static contract checks for the model-agnostic ONNX diagnostics helper.

These checks are source heuristics, not Kotlin compilation or runtime inference.
"""
from __future__ import annotations

import argparse
from pathlib import Path

REQUIRED = (
    "Files.isSymbolicLink(modelFile.toPath())",
    "modelFile.isFile && modelFile.canRead() && modelFile.length() > 0L",
    "intraOpThreads in 1..4",
    'MessageDigest.getInstance("SHA-256")',
    "FileInputStream(modelFile).use",
    "OnnxModelSession(modelFile, intraOpThreads).use",
    "session.inputNames().sorted()",
    "session.outputNames().sorted()",
    "session.describeIO()",
    "session.executionBackendDescription()",
    "import ai.onnxruntime.TensorInfo",
    "info is TensorInfo",
    "info.shape",
    "info.type",
    "info.onnxType",
)
FORBIDDEN = (
    "OrtCUDAExecutionProvider",
    "OrtTensorRTExecutionProvider",
    "downloadModel(",
    "FaceSwapImageProcessor().process(",
)

def validate(source: str) -> list[str]:
    failures = [f"missing required diagnostic marker: {item}" for item in REQUIRED if item not in source]
    failures.extend(f"unexpected scope expansion: {item}" for item in FORBIDDEN if item in source)
    return failures

def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", nargs="?", type=Path, default=Path(
        "app/src/main/java/vn/trolyai/app/OnnxModelDiagnostics.kt"))
    args = parser.parse_args()
    try:
        source = args.source.read_text(encoding="utf-8")
    except OSError as exc:
        print(f"FAIL: cannot read diagnostics source: {exc}")
        return 1
    failures = validate(source)
    if failures:
        print("FAIL: ONNX diagnostics source contract:")
        for failure in failures:
            print(f"  - {failure}")
        return 1
    print("PASS: safe local-file inspection, bounded intra-op threads, SHA-256, provider and graph I/O reporting markers found.")
    print("WARNING: static checks do not execute ONNX inference or certify model purpose/licensing.")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

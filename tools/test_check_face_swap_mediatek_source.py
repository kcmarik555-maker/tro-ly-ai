#!/usr/bin/env python3
"""Regression tests for the MediaTek-only source guard.

These tests exercise the guard with synthetic source trees. They do not compile
C++ or prove that preprocessor guards are semantically correct.
"""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import check_face_swap_mediatek_source as guard


class SourceGuardTests(unittest.TestCase):
    def make_tree(self, root: Path, *, cmake: str | None = None,
                  dispatcher: str | None = None, jni: str | None = None) -> Path:
        android = root / "work" / "android"
        files = {
            "app/src/main/cpp/CMakeLists.txt": cmake if cmake is not None else (
                "option(FF_MEDIATEK_ONLY \"MediaTek build\" OFF)\n"
                "option(FF_NCNN \"ncnn backend\" ON)\n"
                "if(NOT FF_MEDIATEK_ONLY)\n"
                "  add_library(qnn ffqnn.cpp ffnn_qnn.cpp)\n"
                "endif()\n"
            ),
            "app/src/main/cpp/ffnn.cpp": dispatcher if dispatcher is not None else (
                "// FF_MEDIATEK_ONLY\n"
            ),
            "app/src/main/cpp/ffjni.cpp": jni if jni is not None else (
                "// FF_MEDIATEK_ONLY\n"
                + "\n".join(f"NativePipe_{name}" for name in (
                    "probeTier", "probeTierChain", "probeFp16", "probeDeviceInfo"
                ))
            ),
            "app/src/main/cpp/ffnn_ncnn.cpp": (
                '#include "net.h"\\n#ifdef FFNN_HAVE_NCNN\\n'
                "bool ncnnInit();\\nvoid* ncnnOpen();\\n"
                "bool ncnnExecute();\\nDeviceInfo ncnnDeviceInfo();\\n"
                "net.load_param(path); net.load_model(path);\\n"
                "net.create_extractor(); ex.input(name, mat); ex.extract(name, out);\\n"
            ),
            "app/src/main/cpp/ffnn.h": "enum class Backend {};\nenum class Placement {};\n",
            "stage_ncnn.sh": "libncnn.a\nSTAGED.txt\n",
        }
        for rel, body in files.items():
            path = android / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(body, encoding="utf-8")
        return android

    def run_guard(self, android: Path) -> tuple[int, str]:
        output = io.StringIO()
        with patch.object(sys, "argv", ["check_face_swap_mediatek_source.py", str(android)]):
            with contextlib.redirect_stdout(output):
                result = guard.main()
        return result, output.getvalue()

    def test_accepts_synthetic_tree_with_required_markers(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            result, output = self.run_guard(self.make_tree(Path(tmp)))
        self.assertEqual(result, 0, output)
        self.assertIn("PASS:", output)
        self.assertIn("WARNING:", output)

    def test_rejects_missing_ncnn_backend(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            android = self.make_tree(Path(tmp))
            (android / "app/src/main/cpp/ffnn_ncnn.cpp").unlink()
            result, output = self.run_guard(android)
        self.assertEqual(result, 1)
        self.assertIn("ffnn_ncnn.cpp", output)

    def test_rejects_missing_staging_helper(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            android = self.make_tree(Path(tmp))
            (android / "stage_ncnn.sh").unlink()
            result, output = self.run_guard(android)
        self.assertEqual(result, 1)
        self.assertIn("stage_ncnn.sh", output)

    def test_rejects_missing_required_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            android = self.make_tree(Path(tmp))
            (android / "app/src/main/cpp/ffjni.cpp").unlink()
            result, output = self.run_guard(android)
        self.assertEqual(result, 1)
        self.assertIn("Missing required source file", output)

    def test_rejects_missing_ncnn_marker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            android = self.make_tree(Path(tmp), cmake="option(FF_MEDIATEK_ONLY OFF)\n")
            result, output = self.run_guard(android)
        self.assertEqual(result, 1)
        self.assertIn("missing required MediaTek build marker FF_NCNN", output)

    def test_rejects_unrecognised_qnn_source_guard(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cmake = (
                "option(FF_MEDIATEK_ONLY OFF)\n"
                "option(FF_NCNN ON)\n"
                "add_library(qnn ffqnn.cpp ffnn_qnn.cpp)\n"
            )
            result, output = self.run_guard(self.make_tree(Path(tmp), cmake=cmake))
        self.assertEqual(result, 1)
        self.assertIn("ffqnn.cpp appears without a recognizable", output)

    def test_rejects_missing_jni_probe_surface(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            jni = "// FF_MEDIATEK_ONLY\nNativePipe_probeTier\n"
            result, output = self.run_guard(self.make_tree(Path(tmp), jni=jni))
        self.assertEqual(result, 1)
        self.assertIn("expected JNI method probeTierChain not found", output)

    def test_rejects_missing_ncnn_execute_symbol(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            android = self.make_tree(Path(tmp))
            backend = android / "app/src/main/cpp/ffnn_ncnn.cpp"
            backend.write_text(
                "#ifdef FFNN_HAVE_NCNN\\nbool ncnnInit();\\nvoid* ncnnOpen();\\n"
                "DeviceInfo ncnnDeviceInfo();\\n",
                encoding="utf-8",
            )
            result, output = self.run_guard(android)
        self.assertEqual(result, 1)
        self.assertIn("expected backend symbol ncnnExecute", output)

    def test_rejects_incomplete_backend_seam(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            android = self.make_tree(Path(tmp))
            seam = android / "app/src/main/cpp/ffnn.h"
            seam.write_text("enum class Backend {};\\n", encoding="utf-8")
            result, output = self.run_guard(android)
        self.assertEqual(result, 1)
        self.assertIn("expected backend/placement seam declarations", output)

    def test_rejects_incomplete_staging_provenance(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            android = self.make_tree(Path(tmp))
            stager = android / "stage_ncnn.sh"
            stager.write_text("libncnn.a\\n", encoding="utf-8")
            result, output = self.run_guard(android)
        self.assertEqual(result, 1)
        self.assertIn("archive staging and provenance recording", output)

    def test_rejects_backend_without_real_ncnn_inference_calls(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            android = self.make_tree(Path(tmp))
            backend = android / "app/src/main/cpp/ffnn_ncnn.cpp"
            backend.write_text(
                '#include "net.h"\\n#ifdef FFNN_HAVE_NCNN\\n'
                "bool ncnnInit();\\nvoid* ncnnOpen(); bool ncnnExecute();\\n"
                "DeviceInfo ncnnDeviceInfo();\\n",
                encoding="utf-8",
            )
            result, output = self.run_guard(android)
        self.assertEqual(result, 1)
        self.assertIn("missing required MediaTek build marker load_param", output)

    def test_rejects_missing_ncnn_open_marker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            android = self.make_tree(Path(tmp))
            backend = android / "app/src/main/cpp/ffnn_ncnn.cpp"
            backend.write_text(
                "#ifdef FFNN_HAVE_NCNN\\nbool ncnnInit();\\n"
                "bool ncnnExecute();\\nDeviceInfo ncnnDeviceInfo();\\n",
                encoding="utf-8",
            )
            result, output = self.run_guard(android)
        self.assertEqual(result, 1)
        self.assertIn("missing required MediaTek build marker ncnnOpen", output)


if __name__ == "__main__":
    unittest.main()

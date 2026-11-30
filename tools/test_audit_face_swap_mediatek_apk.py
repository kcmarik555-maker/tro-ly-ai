#!/usr/bin/env python3
"""Regression tests for audit_face_swap_mediatek_apk.py (stdlib only)."""
from __future__ import annotations

import importlib.util
import tempfile
import unittest
import zipfile
from pathlib import Path

SCRIPT = Path(__file__).with_name("audit_face_swap_mediatek_apk.py")
SPEC = importlib.util.spec_from_file_location("apk_audit", SCRIPT)
assert SPEC and SPEC.loader
apk_audit = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(apk_audit)


class ApkAuditTests(unittest.TestCase):
    def make_apk(self, entries: dict[str, bytes]) -> str:
        tmp = tempfile.NamedTemporaryFile(suffix=".apk", delete=False)
        tmp.close()
        with zipfile.ZipFile(tmp.name, "w") as apk:
            for name, data in entries.items():
                apk.writestr(name, data)
        self.addCleanup(Path(tmp.name).unlink, missing_ok=True)
        return tmp.name

    def test_accepts_arm64_ncnn_native_library(self):
        path = self.make_apk({"lib/arm64-v8a/libfacefusion.so": b"not real ELF"})
        findings, native = apk_audit.inspect_apk(path)
        self.assertEqual(findings, [])
        self.assertEqual(native, ["lib/arm64-v8a/libfacefusion.so"])

    def test_rejects_qnn_library_anywhere_in_archive(self):
        path = self.make_apk({
            "lib/arm64-v8a/libfacefusion.so": b"x",
            "assets/runtime/libQnnHtp.so": b"x",
        })
        findings, _ = apk_audit.inspect_apk(path)
        self.assertTrue(any("libQnnHtp.so" in item for item in findings))

    def test_rejects_hexagon_skeleton_asset(self):
        path = self.make_apk({"assets/hexagon-v68/skel.so": b"x"})
        findings, _ = apk_audit.inspect_apk(path)
        self.assertTrue(findings)

    def test_reports_no_native_libraries(self):
        path = self.make_apk({"assets/models/manifest.json": b"{}"})
        findings, native = apk_audit.inspect_apk(path)
        self.assertEqual(native, [])
        self.assertEqual(findings, [])

    def test_corrupt_archive_raises_bad_zip(self):
        tmp = tempfile.NamedTemporaryFile(suffix=".apk", delete=False)
        tmp.write(b"not a zip")
        tmp.close()
        self.addCleanup(Path(tmp.name).unlink, missing_ok=True)
        with self.assertRaises(zipfile.BadZipFile):
            apk_audit.inspect_apk(tmp.name)


if __name__ == "__main__":
    unittest.main()

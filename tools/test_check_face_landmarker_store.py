#!/usr/bin/env python3
"""Regression tests for Face Landmarker downloader source-security checks."""
from __future__ import annotations

import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import check_face_landmarker_store as guard

VALID = """
instanceFollowRedirects = false
MAX_REDIRECTS = 3
ALLOWED_HOST = "storage.googleapis.com"
validateDownloadUrl(currentUrl)
validateDownloadUrl(nextUrl)
StandardCopyOption.ATOMIC_MOVE
StandardCopyOption.REPLACE_EXISTING
MessageDigest.getInstance("SHA-256")
EXPECTED_BYTES
temp.delete()
File.createTempFile("face_landmarker-", ".part", modelDir)
"""

class DownloaderGuardTests(unittest.TestCase):
    def test_accepts_secure_source_markers(self):
        self.assertEqual(guard.validate(VALID), [])

    def test_rejects_automatic_redirects(self):
        failures = guard.validate(VALID + "\ninstanceFollowRedirects = true")
        self.assertTrue(any("unsafe redirect" in item for item in failures))

    def test_rejects_missing_redirect_target_validation(self):
        failures = guard.validate(VALID.replace("validateDownloadUrl(nextUrl)", ""))
        self.assertTrue(any("validateDownloadUrl(nextUrl)" in item for item in failures))

    def test_rejects_non_atomic_replacement(self):
        failures = guard.validate(VALID.replace("StandardCopyOption.ATOMIC_MOVE", ""))
        self.assertTrue(any("ATOMIC_MOVE" in item for item in failures))

    def test_rejects_deleting_existing_model_before_replacement(self):
        failures = guard.validate(VALID + "\nmodelFile.delete()")
        self.assertTrue(any("must not delete" in item for item in failures))

    def test_rejects_non_unique_staging_file(self):
        failures = guard.validate(VALID.replace('File.createTempFile("face_landmarker-", ".part", modelDir)', "File(modelDir, \"fixed.part\")"))
        self.assertTrue(any("unique temporary file" in item for item in failures))

    def test_cli_reads_source_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "store.kt"
            path.write_text(VALID, encoding="utf-8")
            output = io.StringIO()
            with patch.object(sys, "argv", ["check_face_landmarker_store.py", str(path)]):
                with contextlib.redirect_stdout(output):
                    result = guard.main()
        self.assertEqual(result, 0, output.getvalue())
        self.assertIn("PASS:", output.getvalue())

if __name__ == "__main__":
    unittest.main()

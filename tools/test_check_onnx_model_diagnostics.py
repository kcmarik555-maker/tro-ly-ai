#!/usr/bin/env python3
"""Regression tests for ONNX diagnostics source-contract checks."""
import unittest

from tools import check_onnx_model_diagnostics as guard

VALID = """
Files.isSymbolicLink(modelFile.toPath())
modelFile.isFile && modelFile.canRead() && modelFile.length() > 0L
intraOpThreads in 1..4
MessageDigest.getInstance("SHA-256")
FileInputStream(modelFile).use
OnnxModelSession(modelFile, intraOpThreads).use
session.inputNames().sorted()
session.outputNames().sorted()
session.describeIO()
session.executionBackendDescription()
import ai.onnxruntime.TensorInfo
info is TensorInfo
info.shape
info.type
info.onnxType
"""

class DiagnosticsGuardTests(unittest.TestCase):
    def test_accepts_expected_local_diagnostics_contract(self):
        self.assertEqual(guard.validate(VALID), [])

    def test_rejects_missing_hash(self):
        failures = guard.validate(VALID.replace('MessageDigest.getInstance("SHA-256")', ""))
        self.assertTrue(any("SHA-256" in item for item in failures))

    def test_rejects_unbounded_thread_configuration(self):
        failures = guard.validate(VALID.replace("intraOpThreads in 1..4", "intraOpThreads > 0"))
        self.assertTrue(any("intraOpThreads in 1..4" in item for item in failures))

    def test_rejects_accidental_gpu_scope(self):
        failures = guard.validate(VALID + "\nOrtCUDAExecutionProvider")
        self.assertTrue(any("scope expansion" in item for item in failures))

    def test_rejects_model_downloader_scope(self):
        failures = guard.validate(VALID + "\ndownloadModel(url)")
        self.assertTrue(any("scope expansion" in item for item in failures))

if __name__ == "__main__":
    unittest.main()

import unittest

from tools.resolve_hf_model_provenance import ProvenanceError, resolve_metadata


REVISION = "0123456789abcdef0123456789abcdef01234567"
DIGEST = "a" * 64


def payload():
    return {
        "sha": REVISION,
        "siblings": [{
            "rfilename": "alphaface_256.onnx",
            "lfs": {"sha256": DIGEST, "size": 582000000},
        }],
    }


class HuggingFaceProvenanceTests(unittest.TestCase):
    def test_resolves_full_revision_lfs_hash_and_exact_size(self):
        result = resolve_metadata(payload(), "facefusion/models-3.9.0", "alphaface_256.onnx")
        self.assertEqual(result["revision"], REVISION)
        self.assertEqual(result["sha256"], DIGEST)
        self.assertEqual(result["size_bytes"], 582000000)
        self.assertEqual(
            result["source_url"],
            f"https://huggingface.co/facefusion/models-3.9.0/resolve/{REVISION}/alphaface_256.onnx",
        )

    def test_rejects_abbreviated_revision(self):
        data = payload()
        data["sha"] = REVISION[:7]
        with self.assertRaisesRegex(ProvenanceError, "full 40-character"):
            resolve_metadata(data, "facefusion/models-3.9.0", "alphaface_256.onnx")

    def test_rejects_missing_file(self):
        with self.assertRaisesRegex(ProvenanceError, "exactly one file"):
            resolve_metadata(payload(), "facefusion/models-3.9.0", "missing.onnx")

    def test_rejects_missing_lfs_sha256(self):
        data = payload()
        data["siblings"][0]["lfs"] = {"size": 582000000}
        with self.assertRaisesRegex(ProvenanceError, "no LFS metadata|SHA-256"):
            resolve_metadata(data, "facefusion/models-3.9.0", "alphaface_256.onnx")

    def test_rejects_invalid_sha256(self):
        data = payload()
        data["siblings"][0]["lfs"]["sha256"] = "e73fddf3"
        with self.assertRaisesRegex(ProvenanceError, "valid SHA-256"):
            resolve_metadata(data, "facefusion/models-3.9.0", "alphaface_256.onnx")

    def test_rejects_missing_exact_size(self):
        data = payload()
        data["siblings"][0]["lfs"]["size"] = "582000000"
        with self.assertRaisesRegex(ProvenanceError, "exact byte count"):
            resolve_metadata(data, "facefusion/models-3.9.0", "alphaface_256.onnx")

    def test_rejects_ambiguous_duplicate_file_entries(self):
        data = payload()
        data["siblings"].append(dict(data["siblings"][0]))
        with self.assertRaisesRegex(ProvenanceError, "exactly one file"):
            resolve_metadata(data, "facefusion/models-3.9.0", "alphaface_256.onnx")


if __name__ == "__main__":
    unittest.main()

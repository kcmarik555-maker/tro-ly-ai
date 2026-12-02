import hashlib
import tempfile
import unittest
from pathlib import Path

from tools.validate_face_swap_model_catalog import CatalogError, validate_catalog, verify_local_assets


def sample(payload=b"1234567890"):
    return {
        "schema_version": 1,
        "models": [{
            "id": "face-swapper",
            "role": "swapper",
            "revision": "0123456789abcdef0123456789abcdef01234567",
            "sha256": hashlib.sha256(payload).hexdigest(),
            "size_bytes": len(payload),
            "max_download_bytes": len(payload) + 2,
            "source_url": "https://models.example.org/resolve/0123456789abcdef0123456789abcdef01234567/swapper.bin",
            "allowed_hosts": ["models.example.org"],
            "license_id": "LicenseRef-reviewed",
            "license_url": "https://models.example.org/LICENSE",
            "redistribution": "user-provided-only",
            "required": True,
            "files": [{"name": "swapper.bin", "sha256": hashlib.sha256(payload).hexdigest(),
                       "size_bytes": len(payload)}],
        }],
    }


class CatalogValidationTests(unittest.TestCase):
    def test_accepts_complete_catalog_metadata(self):
        self.assertEqual(validate_catalog(sample()), 1)

    def test_rejects_mutable_branch_or_tag_revision(self):
        data = sample()
        data["models"][0]["revision"] = "main"
        with self.assertRaisesRegex(CatalogError, "full immutable"):
            validate_catalog(data)

    def test_rejects_short_commit_revision(self):
        data = sample()
        data["models"][0]["revision"] = "0123456789abcdef"
        with self.assertRaisesRegex(CatalogError, "full immutable"):
            validate_catalog(data)

    def test_rejects_mutable_source_url_even_with_pinned_revision_field(self):
        data = sample()
        data["models"][0]["source_url"] = "https://models.example.org/resolve/main/swapper.bin"
        with self.assertRaisesRegex(CatalogError, "full immutable revision"):
            validate_catalog(data)

    def test_rejects_source_url_pinned_to_different_revision(self):
        data = sample()
        data["models"][0]["source_url"] = (
            "https://models.example.org/resolve/"
            "fedcba9876543210fedcba9876543210fedcba98/swapper.bin"
        )
        with self.assertRaisesRegex(CatalogError, "full immutable revision"):
            validate_catalog(data)

    def test_rejects_boolean_schema_version(self):
        data = sample()
        data["schema_version"] = True
        with self.assertRaisesRegex(CatalogError, "schema_version"):
            validate_catalog(data)

    def test_rejects_missing_license(self):
        data = sample()
        del data["models"][0]["license_id"]
        with self.assertRaisesRegex(CatalogError, "missing fields"):
            validate_catalog(data)

    def test_rejects_http_source(self):
        data = sample()
        data["models"][0]["source_url"] = "http://models.example.org/swapper.bin"
        with self.assertRaisesRegex(CatalogError, "HTTPS"):
            validate_catalog(data)

    def test_rejects_unapproved_source_host(self):
        data = sample()
        data["models"][0]["source_url"] = "https://evil.example/resolve/0123456789abcdef0123456789abcdef01234567/swapper.bin"
        with self.assertRaisesRegex(CatalogError, "allowed_hosts"):
            validate_catalog(data)

    def test_rejects_path_traversal_filename(self):
        data = sample()
        data["models"][0]["files"][0]["name"] = "../payload.bin"
        with self.assertRaisesRegex(CatalogError, "plain filename"):
            validate_catalog(data)

    def test_rejects_size_mismatch(self):
        data = sample()
        data["models"][0]["size_bytes"] = 11
        with self.assertRaisesRegex(CatalogError, "sum of files"):
            validate_catalog(data)

    def test_rejects_duplicate_model_id(self):
        data = sample()
        data["models"].append(dict(data["models"][0]))
        with self.assertRaisesRegex(CatalogError, "duplicate ID"):
            validate_catalog(data)

    def test_rejects_unknown_redistribution_state(self):
        data = sample()
        data["models"][0]["redistribution"] = "free"
        with self.assertRaisesRegex(CatalogError, "redistribution"):
            validate_catalog(data)

    def test_verifies_local_file_hash_and_size(self):
        payload = b"1234567890"
        with tempfile.TemporaryDirectory() as temp:
            Path(temp, "swapper.bin").write_bytes(payload)
            self.assertEqual(verify_local_assets(sample(payload), temp), 1)

    def test_rejects_local_file_hash_mismatch(self):
        with tempfile.TemporaryDirectory() as temp:
            Path(temp, "swapper.bin").write_bytes(b"wrong data")
            with self.assertRaisesRegex(CatalogError, "size mismatch|SHA-256 mismatch"):
                verify_local_assets(sample(), temp)

    def test_rejects_missing_local_asset(self):
        with tempfile.TemporaryDirectory() as temp:
            with self.assertRaisesRegex(CatalogError, "missing"):
                verify_local_assets(sample(), temp)


if __name__ == "__main__":
    unittest.main()

import unittest

from validate_face_swap_model_catalog import CatalogError, validate_catalog


def sample():
    return {
        "schema_version": 1,
        "models": [{
            "id": "face-swapper",
            "role": "swapper",
            "revision": "release-1",
            "sha256": "a" * 64,
            "size_bytes": 10,
            "max_download_bytes": 12,
            "source_url": "https://models.example.org/swapper.bin",
            "allowed_hosts": ["models.example.org"],
            "license_id": "LicenseRef-reviewed",
            "license_url": "https://models.example.org/LICENSE",
            "redistribution": "user-provided-only",
            "required": True,
            "files": [{"name": "swapper.bin", "sha256": "b" * 64, "size_bytes": 10}],
        }],
    }


class CatalogValidationTests(unittest.TestCase):
    def test_accepts_complete_catalog_metadata(self):
        self.assertEqual(validate_catalog(sample()), 1)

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
        data["models"][0]["source_url"] = "https://evil.example/swapper.bin"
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


if __name__ == "__main__":
    unittest.main()

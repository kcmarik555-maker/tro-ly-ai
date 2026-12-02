#!/usr/bin/env python3
"""Validate a Face Swap model catalog and optionally verify local model assets.

Catalog validation is metadata-only. Local verification checks file sizes and
SHA-256 digests; neither check grants redistribution rights or proves model safety.
"""
import argparse
import hashlib
import json
import re
import stat
import sys
from pathlib import Path
from urllib.parse import urlparse

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REVISION_RE = re.compile(r"^[0-9a-f]{40}$")
ID_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
ALLOWED_REDISTRIBUTION = {"allowed", "not-allowed", "user-provided-only", "pending-review"}
REQUIRED_MODEL_FIELDS = {
    "id", "role", "revision", "sha256", "size_bytes", "max_download_bytes",
    "source_url", "allowed_hosts", "license_id", "license_url",
    "redistribution", "required", "files",
}
REQUIRED_FILE_FIELDS = {"name", "sha256", "size_bytes"}


class CatalogError(ValueError):
    pass


def _https_url(value, field):
    if not isinstance(value, str):
        raise CatalogError(f"{field}: must be a URL string")
    parsed = urlparse(value)
    if parsed.scheme != "https" or not parsed.hostname or parsed.username or parsed.password:
        raise CatalogError(f"{field}: must be an HTTPS URL without credentials")
    return parsed


def validate_catalog(data):
    if not isinstance(data, dict) or type(data.get("schema_version")) is not int or data["schema_version"] != 1:
        raise CatalogError("schema_version must be integer 1")
    models = data.get("models")
    if not isinstance(models, list) or not models:
        raise CatalogError("models must be a non-empty array")

    ids, filenames = set(), set()
    for index, model in enumerate(models):
        prefix = f"models[{index}]"
        if not isinstance(model, dict):
            raise CatalogError(f"{prefix}: must be an object")
        missing = REQUIRED_MODEL_FIELDS - model.keys()
        if missing:
            raise CatalogError(f"{prefix}: missing fields: {', '.join(sorted(missing))}")
        model_id = model["id"]
        if not isinstance(model_id, str) or not ID_RE.fullmatch(model_id):
            raise CatalogError(f"{prefix}.id: invalid stable ID")
        if model_id in ids:
            raise CatalogError(f"{prefix}.id: duplicate ID {model_id}")
        ids.add(model_id)
        for field in ("role", "license_id"):
            if not isinstance(model[field], str) or not model[field].strip():
                raise CatalogError(f"{prefix}.{field}: must be non-empty")
        revision = model["revision"]
        if not isinstance(revision, str) or not REVISION_RE.fullmatch(revision):
            raise CatalogError(f"{prefix}.revision: expected a full immutable 40-character commit SHA; branches and tags are not accepted")
        if not isinstance(model["sha256"], str) or not SHA256_RE.fullmatch(model["sha256"]):
            raise CatalogError(f"{prefix}.sha256: expected lowercase SHA-256")
        size, maximum = model["size_bytes"], model["max_download_bytes"]
        if type(size) is not int or size <= 0:
            raise CatalogError(f"{prefix}.size_bytes: must be a positive integer")
        if type(maximum) is not int or maximum < size:
            raise CatalogError(f"{prefix}.max_download_bytes: must be >= size_bytes")
        if type(model["required"]) is not bool:
            raise CatalogError(f"{prefix}.required: must be boolean")
        if not isinstance(model["redistribution"], str) or model["redistribution"] not in ALLOWED_REDISTRIBUTION:
            raise CatalogError(f"{prefix}.redistribution: unsupported status")
        source = _https_url(model["source_url"], f"{prefix}.source_url")
        # The immutable revision must also be present in the download URL.
        # A pinned metadata field paired with /resolve/main is still mutable.
        source_path_segments = [segment for segment in source.path.split("/") if segment]
        if revision not in source_path_segments:
            raise CatalogError(
                f"{prefix}.source_url: must contain the full immutable revision as a path segment"
            )
        _https_url(model["license_url"], f"{prefix}.license_url")
        hosts = model["allowed_hosts"]
        if not isinstance(hosts, list) or not hosts or any(
            not isinstance(host, str) or not host or host != host.lower() for host in hosts
        ):
            raise CatalogError(f"{prefix}.allowed_hosts: must be a non-empty lowercase host array")
        if source.hostname.lower() not in hosts:
            raise CatalogError(f"{prefix}.source_url: host is not in allowed_hosts")
        files = model["files"]
        if not isinstance(files, list) or not files:
            raise CatalogError(f"{prefix}.files: must be a non-empty array")
        total = 0
        for file_index, entry in enumerate(files):
            file_prefix = f"{prefix}.files[{file_index}]"
            if not isinstance(entry, dict) or REQUIRED_FILE_FIELDS - entry.keys():
                raise CatalogError(f"{file_prefix}: missing required file metadata")
            name = entry["name"]
            if (not isinstance(name, str) or not name or "/" in name or "\\" in name
                    or name in {".", ".."}):
                raise CatalogError(f"{file_prefix}.name: must be a plain filename")
            if name in filenames:
                raise CatalogError(f"{file_prefix}.name: duplicate filename {name}")
            filenames.add(name)
            if not isinstance(entry["sha256"], str) or not SHA256_RE.fullmatch(entry["sha256"]):
                raise CatalogError(f"{file_prefix}.sha256: expected lowercase SHA-256")
            file_size = entry["size_bytes"]
            if type(file_size) is not int or file_size <= 0:
                raise CatalogError(f"{file_prefix}.size_bytes: must be a positive integer")
            total += file_size
        if total != size:
            raise CatalogError(f"{prefix}: size_bytes must equal sum of files ({total})")
        if total > maximum:
            raise CatalogError(f"{prefix}: total file size exceeds max_download_bytes")
    return len(models)


def verify_local_assets(data, asset_dir):
    root = Path(asset_dir).resolve(strict=True)
    if not root.is_dir():
        raise CatalogError("asset directory must be a directory")
    verified = 0
    for model in data["models"]:
        for entry in model["files"]:
            path = root / entry["name"]
            if path.is_symlink() or not path.is_file():
                raise CatalogError(f"{entry['name']}: missing, non-regular, or symlink asset")
            info = path.stat()
            if not stat.S_ISREG(info.st_mode):
                raise CatalogError(f"{entry['name']}: asset is not a regular file")
            if info.st_size != entry["size_bytes"]:
                raise CatalogError(f"{entry['name']}: size mismatch")
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
            if digest.hexdigest() != entry["sha256"]:
                raise CatalogError(f"{entry['name']}: SHA-256 mismatch")
            verified += 1
    return verified


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    parser.add_argument("--verify-dir", type=Path, help="also verify each catalog file in this local directory")
    args = parser.parse_args()
    try:
        data = json.loads(args.catalog.read_text(encoding="utf-8"))
        count = validate_catalog(data)
        verified = verify_local_assets(data, args.verify_dir) if args.verify_dir else None
    except (OSError, json.JSONDecodeError, CatalogError) as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 1
    suffix = f"; verified {verified} local files" if verified is not None else "; metadata only"
    print(f"VALID: {count} model entries{suffix}; license rights still require review")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

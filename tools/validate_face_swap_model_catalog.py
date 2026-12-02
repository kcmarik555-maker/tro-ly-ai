#!/usr/bin/env python3
"""Validate a reviewed, static Face Swap model catalog before it is committed.

This checks catalog metadata only; it does not authenticate a remote catalog or
make unreviewed model weights legally distributable.
"""
import argparse
import json
import re
import sys
from pathlib import Path
from urllib.parse import urlparse

SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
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
    if not isinstance(data, dict) or data.get("schema_version") != 1:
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
        for field in ("role", "revision", "license_id"):
            if not isinstance(model[field], str) or not model[field].strip():
                raise CatalogError(f"{prefix}.{field}: must be non-empty")
        if not SHA256_RE.fullmatch(str(model["sha256"])):
            raise CatalogError(f"{prefix}.sha256: expected lowercase SHA-256")
        size, maximum = model["size_bytes"], model["max_download_bytes"]
        if type(size) is not int or size <= 0:
            raise CatalogError(f"{prefix}.size_bytes: must be a positive integer")
        if type(maximum) is not int or maximum < size:
            raise CatalogError(f"{prefix}.max_download_bytes: must be >= size_bytes")
        if type(model["required"]) is not bool:
            raise CatalogError(f"{prefix}.required: must be boolean")
        if model["redistribution"] not in ALLOWED_REDISTRIBUTION:
            raise CatalogError(f"{prefix}.redistribution: unsupported status")
        source = _https_url(model["source_url"], f"{prefix}.source_url")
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
            if not SHA256_RE.fullmatch(str(entry["sha256"])):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("catalog", type=Path)
    args = parser.parse_args()
    try:
        count = validate_catalog(json.loads(args.catalog.read_text(encoding="utf-8")))
    except (OSError, json.JSONDecodeError, CatalogError) as exc:
        print(f"INVALID: {exc}", file=sys.stderr)
        return 1
    print(f"VALID: {count} model entries; metadata only, weights/licenses still require review")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

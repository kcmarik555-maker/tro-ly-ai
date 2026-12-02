#!/usr/bin/env python3
"""Resolve immutable Hugging Face model-file provenance without downloading weights.

This reports repository commit SHA plus LFS SHA-256 and exact byte count when
Hugging Face exposes them. It does not review licenses or inspect ONNX graphs.
"""
import argparse
import json
import re
import sys
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

SHA40_RE = re.compile(r"^[0-9a-f]{40}$")
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
REPO_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*/[A-Za-z0-9][A-Za-z0-9_.-]*$")
MAX_RESPONSE_BYTES = 2 * 1024 * 1024


class ProvenanceError(ValueError):
    pass


def resolve_metadata(payload, repo_id, filename):
    if not isinstance(payload, dict):
        raise ProvenanceError("Hub response must be a JSON object")
    revision = payload.get("sha")
    if not isinstance(revision, str) or not SHA40_RE.fullmatch(revision):
        raise ProvenanceError("Hub response did not contain a full 40-character commit SHA")
    siblings = payload.get("siblings")
    if not isinstance(siblings, list):
        raise ProvenanceError("Hub response did not contain a siblings file list")
    matches = [item for item in siblings if isinstance(item, dict) and item.get("rfilename") == filename]
    if len(matches) != 1:
        raise ProvenanceError(f"Expected exactly one file entry for {filename!r}")
    item = matches[0]
    lfs = item.get("lfs")
    if not isinstance(lfs, dict):
        raise ProvenanceError("File has no LFS metadata; refusing to infer a SHA-256")
    digest = lfs.get("sha256")
    size = lfs.get("size")
    if not isinstance(digest, str) or not SHA256_RE.fullmatch(digest):
        raise ProvenanceError("LFS metadata did not contain a valid SHA-256")
    if type(size) is not int or size <= 0:
        raise ProvenanceError("LFS metadata did not contain a positive exact byte count")
    return {
        "repository": repo_id,
        "revision": revision,
        "filename": filename,
        "size_bytes": size,
        "sha256": digest,
        "source_url": f"https://huggingface.co/{repo_id}/resolve/{revision}/{filename}",
        "metadata_source": f"https://huggingface.co/api/models/{repo_id}?blobs=true",
        "verification_note": "Hub LFS metadata; independently verify SHA-256 after downloading the file.",
    }


def fetch_hub_metadata(repo_id, timeout=20):
    if not isinstance(repo_id, str) or not REPO_RE.fullmatch(repo_id):
        raise ProvenanceError("Repository must be a plain namespace/name identifier")
    url = f"https://huggingface.co/api/models/{repo_id}?blobs=true"
    request = Request(url, headers={"Accept": "application/json", "User-Agent": "tro-ly-ai-provenance/1.0"})
    try:
        with urlopen(request, timeout=timeout) as response:
            final_url = response.geturl()
            if not final_url.startswith("https://huggingface.co/"):
                raise ProvenanceError("Unexpected metadata redirect host")
            raw = response.read(MAX_RESPONSE_BYTES + 1)
    except (HTTPError, URLError, TimeoutError) as exc:
        raise ProvenanceError(f"Could not retrieve Hugging Face metadata: {exc}") from exc
    if len(raw) > MAX_RESPONSE_BYTES:
        raise ProvenanceError("Hugging Face metadata response exceeded the size limit")
    try:
        return json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ProvenanceError("Hugging Face returned invalid UTF-8 JSON") from exc


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="Hugging Face namespace/repository")
    parser.add_argument("--file", required=True, help="Exact file path within the repository")
    args = parser.parse_args(argv)
    if not args.file or args.file.startswith("/") or ".." in args.file.split("/") or "\\\\" in args.file:
        parser.error("--file must be a safe relative repository path")
    try:
        metadata = resolve_metadata(fetch_hub_metadata(args.repo), args.repo, args.file)
    except ProvenanceError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(metadata, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

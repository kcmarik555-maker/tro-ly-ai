# Face Swap model downloader: security design

Status: implementation specification. Nothing in this document claims the downloader has been modified or tested. It applies to the MediaTek/ ncnn first-release derivative.

## Trust model

A model download is an untrusted network input. TLS protects transport but is not sufficient by itself: the downloader must authenticate the model metadata independently, and it must never treat a downloaded model as executable code.

## Required download flow

1. The app contains a reviewed, immutable model-manifest revision and its expected SHA-256 digest (or individual expected hashes for every permitted file).
2. Fetch the manifest only from HTTPS, with redirects disabled or validated at every hop against a small explicit hostname allowlist.
3. Enforce a strict maximum manifest size, UTF-8 decoding, schema version, and allowlisted model IDs/filenames. Reject unknown keys or malformed entries as appropriate.
4. Verify the manifest digest against the value compiled into the app **before** using any file URL, filename, or model hash from the manifest.
5. Validate each model entry: unique ID, safe filename (no path separators, traversal, control characters), HTTPS URL on an allowed host, known model license, size limit, and 64-character SHA-256.
6. Download to a unique temporary file in app-private storage. Enforce a byte limit while streaming; do not trust Content-Length. Support cancellation and bounded retry with backoff.
7. Hash the temporary file incrementally. Only when the size and SHA-256 match the reviewed manifest may the file be atomically moved to its final model path.
8. On any error, cancel/close the connection, delete the partial file, and leave the previous valid model untouched.
9. On startup, verify existing model files against pinned hashes before use. A mismatch quarantines or deletes the file and requires re-download.
10. Keep model data separate from executable code. Never load model downloads as dex, jar, scripts, native libraries, plugins, or shell commands.

## Host and redirect policy

- HTTPS only; reject cleartext HTTP.
- Allow only reviewed hosts needed for the pinned model release (for example, the approved model repository and its explicitly approved CDN).
- Validate the final URL after each redirect. Reject scheme downgrade, unexpected host, redirect loops, and excessive redirect count.
- Do not permit manifest-controlled arbitrary hosts. URLs should be mapped from a reviewed model release or strictly validated against the allowlist.
- Remove the unofficial mirror option from the release UI and code path; a mirror is not allowed merely because its checksum matches a mutable remote manifest.

## Resource limits (initial policy values; must be adjusted using real model sizes)

| Resource | Proposed limit |
|---|---:|
| Manifest | 256 KiB |
| Redirects | 3 |
| Retries | 2 after initial attempt |
| Concurrent downloads | 1 |
| Download timeout | 30 s connect / 120 s read |
| Model file size | explicit per-file cap in the pinned manifest |
| Free disk reserve | 1 GiB before starting (or a documented device-specific minimum) |

These are conservative design targets, not measured requirements. Model-specific file caps must be derived from the reviewed model catalog; do not use one guessed cap for every model.

## User-facing transparency

For each model, show:
- display name and role (detector, landmark, recognition, swapper, gate, enhancer);
- exact version/revision and source host;
- expected file size and SHA-256 verification status;
- license and whether the app may redistribute it;
- download progress, cancel control, and storage estimate.

No telemetry should be sent for selected media, face crops, embeddings, processing results, or errors containing private file paths. Model downloads should be the only network traffic needed for offline processing, aside from any separately disclosed update check.

## Test matrix

- [ ] Correct pinned manifest accepted.
- [ ] Modified manifest digest rejected before parsing download URLs.
- [ ] HTTP, unknown hosts, redirects to unknown hosts, and downgrade rejected.
- [ ] Oversized manifest and malformed schema rejected.
- [ ] Unsafe filenames/path traversal rejected.
- [ ] Content-Length missing, false, or over cap handled safely.
- [ ] Download truncated, cancelled, timeout, and retry tested.
- [ ] Hash mismatch deletes partial data and never replaces valid model.
- [ ] Disk full leaves no corrupt final model.
- [ ] Existing model tampering detected at startup.
- [ ] Two simultaneous requests cannot collide or corrupt the model directory.
- [ ] Offline processing makes no network requests after required models are present.

## Release blockers

- A mutable `resolve/main` manifest is not an acceptable trust anchor.
- The unofficial mirror is not acceptable for the privacy-first release.
- A hash supplied by the same untrusted manifest is only corruption detection, not independent authenticity.
- Do not implement or claim this design until the downloader source is changed, reviewed, and tested.

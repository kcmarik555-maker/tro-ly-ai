# Face Swap first-release hardening checklist

Status: planning checklist only. Items below are not implemented or tested unless checked in a future commit. Target is Redmi K40 Gaming (Dimensity 1200, Android 12, ARM64).

## P0 — Model download trust and privacy

- [ ] Remove the unofficial mirror selection from the release UI and downloader.
- [ ] Replace mutable model-manifest `resolve/main` URLs with an immutable, reviewed model revision.
- [ ] Pin the expected manifest SHA-256 in app source or pin each model's SHA-256 independently; reject any manifest mismatch before parsing model entries.
- [ ] Enforce HTTPS and an explicit host allowlist for requests and redirect destinations. Reject HTTP downgrade and unexpected redirect hosts.
- [ ] Treat model weights as data only. Reject executable payloads and never load downloaded .so, dex, jar, scripts, or arbitrary code.
- [ ] Show model version, source, file size, hash-verification result, and license status before/after download.
- [ ] Add download cancellation, bounded retries, disk-space checks, and cleanup of partial files.

## P0 — Remove unnecessary attack surface

- [ ] Exclude the optional LAN HTTP API from the first release (service, manifest entries, UI toggles, and code path—not just bind to localhost).
- [ ] Remove camera/microphone/live-capture permissions and features from a file-only first release.
- [ ] Keep media selection on Android's system picker; do not request broad storage access.
- [ ] Confirm no media, face crops, embeddings, audio, or output files are uploaded. Only model downloads and clearly documented update checks may use the network.
- [ ] Disable network access after model setup where practical, or provide a visible offline-processing mode with an auditable network state.

## P0 — Media processing safety

- [ ] Import files with bounded streaming copies; set documented size limits for image, video, and audio.
- [ ] Validate image width, height, and total pixels before full decode; prevent integer overflow in allocation calculations.
- [ ] Validate video duration, resolution, frame rate, and available disk space before processing.
- [ ] Use unique per-job directories; never reuse fixed input/output cache paths across concurrent or interrupted jobs.
- [ ] Put decoder, encoder, muxer, output Image, and buffer release in exception-safe `finally` cleanup.
- [ ] Reset native tracking/global state unconditionally, including early-error and cancellation paths.
- [ ] Delete incomplete outputs and intermediate frames/face crops/embeddings on failure, cancellation, and app exit.
- [ ] Make cancellation responsive and verify it cannot leave codec instances, files, or global state active.

## P1 — Reproducible build and provenance

- [ ] Pin the upstream source commit and every build tool/dependency to immutable versions.
- [ ] Build native code from reviewed source in clean CI; do not use opaque prebuilt native libraries.
- [ ] Record dependency inventory/SBOM, build logs, APK SHA-256, and signing-certificate SHA-256.
- [ ] Confirm the APK is arm64-only and contains no QNN/Hexagon runtimes, skeletons, DSP binaries, or unexplained native libraries.
- [ ] Review all permissions, exported components, services, receivers, deep links, WebView bridges, dynamic loading, shell/process use, and network endpoints.
- [ ] Review source, third-party, and model licenses separately; do not redistribute weights without explicit license clearance.

## P1 — Test gates before any trusted release

- [ ] Static checks and unit tests pass.
- [ ] Both MediaTek-only and ordinary upstream variants compile where applicable; verify the derivative does not break the upstream build.
- [ ] APK archive audit passes and its limitations are recorded.
- [ ] Install and launch on the target Redmi K40 Gaming (Android 12).
- [ ] Still-image swap works with a consented test image.
- [ ] A short 720p video is processed; audio preservation is checked.
- [ ] Cancellation, malformed media, oversized inputs, low-memory conditions, and interrupted downloads are tested.
- [ ] CPU baseline is reliable before Vulkan testing.
- [ ] Vulkan output is compared with CPU and GPU failure/mismatch reliably falls back to CPU.
- [ ] Thermal throttling, repeated jobs, storage exhaustion, and cleanup are tested on-device.
- [ ] Network inspection confirms no user media or derived face data leaves the device.
- [ ] APK signature, checksum, manifest, and native library inventory are independently verified.

## Release wording

Until source integration, builds, APK inspection, and device tests are complete, label the project as an **integration prototype / unverified build plan**. A passing static script or CI check is not evidence that the APK is malware-free, that Vulkan works on Mali-G77, or that the application is compatible with this specific phone.

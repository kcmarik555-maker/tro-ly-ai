# Face Swap Android — Dimensity 1200 implementation notes

## Target device
- Redmi K40 Gaming, MediaTek Dimensity 1200, Mali-G77 GPU, 12 GB RAM.
- Build target: Android ARM64. The existing app uses AGP 8.7.3, Kotlin 2.0.21, NDK 27.2 and CMake 3.22.1.
- Do not assume Qualcomm QNN/Hexagon support. This device must use a portable CPU path first, with Vulkan GPU acceleration only after runtime validation.

## Verified upstream findings (2026-11-30)
- FaceFusion Mobile is a real Android offline photo/video face-swap implementation: https://github.com/AbrahamPaulJ/facefusion-mobile
- Its README states Android 12+ and ARM64; non-Qualcomm phones use GPU (Vulkan) + CPU instead of Hexagon NPU.
- Its published GPU+CPU timing (325 ms/frame at 720p) was measured on a Snapdragon 8 Elite, not on the Dimensity 1200. Mali-G77 performance and driver correctness on this phone remain unverified.
- The project explicitly warns that model files have different licenses. Some listed models are GPL-3.0, Non-Commercial or ResearchRAIL; the app is OpenRAIL-AS. Do not bundle or redistribute model weights until each exact model license and source are audited.
- Latest release notes found during review: v0.9.41 (2026-10-21). Its LivePortrait face editor/animator requires Snapdragon; those processors must not be advertised for the Dimensity device.
- The upstream project uses a content checker and refuses processing if the checker cannot run. Preserve equivalent safeguards and require consent for real-person face swaps.

## Implementation decision
1. Do not reuse the old chat screen as the face-swap UI.
2. Build a dedicated Face Swap screen with explicit source-face and target-photo/video pickers, preview, progress, cancel, and export.
3. Implement a CPU-only baseline first so the feature remains functional when Mali Vulkan is unsupported or produces inconsistent results.
4. Add Vulkan only behind a device/runtime self-test. Compare face-detector outputs against CPU on the same frames; fall back to CPU on disagreement or any driver/runtime error.
5. Video processing must be sequential and bounded-memory: decode one frame, process, encode, release; preserve audio when possible. Never load an entire video into RAM.
6. Keep model downloads separate from the APK, resume downloads, verify SHA-256, show model license/version, and refuse unknown or disallowed model packages.
7. The upstream Android build requires JDK 17, Android SDK 35, NDK 27.2.12479018 and CMake 3.22.1. Its documented native build also expects Qualcomm QNN headers/runtime and optionally staged ncnn libraries; a prebuilt-native shortcut is only safe when binaries match the exact native source and JNI contract. Do not blindly copy those libraries into this project.
8. Before shipping, test on the actual Redmi K40 Gaming: photo swap, 10-second 720p clip, cancellation, low-memory behavior, thermal throttling, and Vulkan-vs-CPU consistency.

## Current status
This branch contains this engineering decision record only. No face-swap engine has been integrated and no APK has been built or device-tested yet. Do not describe this branch as a working face-swap app.

## Existing CI is not a Face Swap build
- The existing `.github/workflows/android.yml` builds the current llama.cpp-based Trợ lý AI APK and checks for `libggml-vulkan.so`, `libggml-cpu.so` and `libtrolyai_native.so`. It does not compile FaceFusion or ncnn.
- The latest observed successful run on 2026-11-30 was run #129 on `experiment/fast-inference` (commit `62300adbb8a7b941266c7115227838eeb65c04d9`). It produced a 26.7 MB artifact named `tro-ly-ai-debug-apk`; this is the old assistant app, not a face-swap APK.
- The workflow branch filter currently includes `main`, `fix/**` and `experiment/**`, but not `feature/**`. The new Face Swap branch therefore does not trigger that workflow. Do not use its artifact as evidence that Face Swap has built.

## Deeper upstream source audit (2026-11-30)
The earlier note that ncnn was merely an optional backend was incomplete: the upstream source already implements a substantial ncnn path.
- `work/android/app/src/main/cpp/ffnn_ncnn.cpp` maps model stems and tensor I/O for YOLOFace, 2DFAN, ArcFace, HyperSwap, GPEN and the NSFW gate. It supports CPU (NEON) and Vulkan.
- Its GPU policy is not a blind switch. Auto mode compares YOLOFace detector output from GPU and CPU on the same deterministic input and rejects GPU for the process if it fails; the CPU remains usable. This is particularly relevant to Mali vendor-driver variance.
- Kotlin exposes persistent backend choice (automatic/QNN/ncnn), ncnn GPU policy (auto/GPU/CPU) and low-memory mode. Pipeline release is required before changing backend settings.
- Video code is already split into bounded frame processing components (VideoFrames/VideoSwapper/EncoderFeed), rather than loading a whole clip into memory.
- The upstream project has a real dedicated Compose UI (SwapScreen, SourceRow, SettingsScreen), model downloader and content gate. Recreating those from scratch in tro-ly-ai would duplicate a large mature subsystem.

## Practical integration decision
Prefer making a dedicated fork/build from the FaceFusion Mobile Android project, then apply a device profile for Dimensity 1200, rather than transplanting dozens of Kotlin/JNI/native files into the unrelated llama.cpp app. Preserve the ncnn CPU fallback and detector agreement check. Do not claim the GPU path works on this exact Redmi until it is tested there.

## Build blockers for a reproducible custom build
- The upstream Android source build requires JDK 17, Android SDK 35, NDK 27.2.12479018 and CMake 3.22.1.
- Its native CMake target includes QNN bridge sources and requires QNN headers even though QNN shared libraries are loaded dynamically at runtime. A non-Qualcomm build therefore needs the matching header set or a carefully separated build variant; merely enabling ncnn does not remove that dependency.
- The staged ncnn archives/headers are intentionally generated locally and ignored by Git (about 162 MB according to the staging script). They are not in the public source tree and cannot be reconstructed by the APK workflow without a reproducible ncnn build/staging step.
- A prebuilt-native build path exists, but it requires trusted matching `libffnative.so`, `libc++_shared.so`, and runtime libraries. Never substitute arbitrary binaries from another version.
- The upstream debug build has a separate application ID and its own model data; it is not an APK of the user's tro-ly-ai project.

## Upstream version pin and compatibility checks (2026-11-30)
- Audited upstream `AbrahamPaulJ/facefusion-mobile` at exact `main` commit `afe1467e4c50c05c401283caedd3795d9d2d88d1` (0.9.41, versionCode 115; commit dated 2026-10-21). Any integration/build must pin this SHA, not track a moving `main`.
- Upstream Android app sets `minSdk = 31` (Android 12) and packages only `arm64-v8a`. Confirm the phone's installed Android version before choosing this base; Android 11 cannot install it without a deliberate and tested compatibility port.
- The model downloader fetches weights separately from Hugging Face (or an unofficial mirror), resumes interrupted downloads and checks SHA-256. The model set is not embedded in the APK; the upstream source explicitly notes licensing prevents sublicensing some weights. Do not bundle or redistribute them until each model's licence and source are checked.
- Upstream's content gate is fail-closed when inference returns an error/NaN. Its Android port documents that it uses a single NSFW model, whereas upstream desktop uses a 2-of-3 vote; this is a known parity limitation, not something to silently remove. Keep the gate and its error handling in any derivative.
- The upstream ncnn content gate and face enhancer are pinned to CPU due to accuracy/correctness measurements; only eligible model stages may use Vulkan. Do not force every graph onto Mali GPU.
- This repository's current feature branch remains an integration assessment only: no upstream source files, model weights, or native binaries have been copied into it, and no Face Swap APK has been produced.

## Packaging and compliance review (2026-11-30)
- The pinned upstream Android wrapper uses Gradle 8.13. The manifest requests INTERNET and network-state permissions for model downloads, foreground data-sync service/notifications, and optional camera/microphone for live features. It sets `allowBackup=false`, `largeHeap=true`, and `extractNativeLibs=true`. These permissions and behaviours should be reviewed before publishing a derivative.
- The pinned upstream tree did not expose a root `LICENSE`, `NOTICE`, or `COPYING` file in its recursive Git tree. This is not evidence that all source/model assets are unrestricted. Obtain explicit source-code licensing clarification and audit every model and third-party library before redistributing a fork or APK.
- The content gate must remain fail-closed: inference failure/NaN is ERROR, not ALLOW. Keep the gate's documented one-model parity limitation visible; do not describe it as identical to upstream desktop's 2-of-3 check.
- Proposed build gate before calling any artifact a Face Swap APK: (1) pin source SHA; (2) build arm64-v8a with ncnn CPU; (3) install on Android 12+; (4) import a consented test portrait and perform a still swap; (5) process a short 720p video with audio preserved; (6) verify cancel, low-memory fallback and gate error behaviour; (7) separately test Vulkan and compare output to CPU on the Redmi K40 Gaming. Until these pass, label artifacts as compile-only/debug and never claim device compatibility.

## Target device and security requirements (user-confirmed 2026-11-30)
- Target: Redmi K40 Gaming, Android 12, ARM64, Dimensity 1200 / Mali-G77. The upstream Android 12+ minimum is satisfied; this does not yet prove the app installs or performs correctly on this device.
- Security requirement: do not distribute an APK as trusted merely because it installs or because a CI job passes. No claim of "100% malware-free" is possible from source review alone.
- Build provenance: build from the pinned, reviewed source commit in a clean GitHub Actions environment; pin Gradle/AGP/NDK/CMake and every fetched dependency by immutable version or commit; do not download or bundle opaque native binaries. Retain build logs, dependency/SBOM inventory, APK SHA-256, and signing-certificate SHA-256.
- Source audit before release: inspect all app and native code for dynamic code loading, downloaded executable libraries, WebView bridges, shell/process execution, accessibility/device-admin abuse, boot persistence, overlay abuse, hidden services, clipboard/SMS/contacts/location access, and unexpected network endpoints. Reject unexplained permissions and trackers.
- Network/privacy: expected network use is limited to explicitly documented model downloads and optional update checks; no upload of selected photos/videos, face embeddings, audio, or results. Verify with code review and network inspection. Prefer an offline processing mode after model download.
- File handling: use Android system photo/video picker and scoped storage; process in app-private cache; clean temporary face crops/embeddings and intermediate frames after processing; never write media to shared storage without user action.
- Supply-chain controls: review licenses and checksums for every model and native dependency; do not use models whose redistribution terms are unclear. Keep model files separate from the APK if license terms require it.
- Release checks: scan the produced APK with reputable multi-engine malware scanning where privacy permits; inspect manifest and packaged native libraries; verify signing identity and SHA-256 from an independently downloaded artifact; install/test on the target device. A scan is supplementary, not proof of safety.
- Until the above audit and device tests pass, any artifact must be labelled unverified/debug, not a safe release.

## Security source audit: model supply chain (2026-11-30)
The pinned upstream downloader currently:
- fetches `manifest.json` from a mutable `resolve/main/` URL over HTTPS;
- accepts each model's SHA-256 value from that same remotely fetched manifest;
- offers an optional unofficial `hf-mirror.com` host;
- uses SHA-256 to detect corruption/tampering relative to the downloaded manifest, but does NOT authenticate the manifest itself against a value pinned in the APK. HTTPS protects the connection to the host, not against a compromised hosting account/repository or malicious upstream release.
Security decision for this derivative:
- Do NOT expose or enable the unofficial mirror in the release build.
- Do NOT trust `resolve/main/` for release model assets. Pin a versioned immutable model revision and embed the expected manifest SHA-256 in reviewed app source (or embed individual model hashes); reject any mismatch before accepting files.
- Restrict redirects to an explicitly reviewed allowlist of HTTPS hosts; reject HTTP, unexpected hosts, and downgrade redirects.
- Treat downloaded model files as untrusted data, not executable code; never load downloaded .so, dex, jar, scripts, or other executable payloads.
- The upstream Gradle source supports a local prebuilt-native directory. Do NOT use that path for a release unless each binary is built from the exact reviewed source in a reproducible build and its SHA-256 is recorded. Prefer compiling native code in CI.
- The current upstream manifest also requests CAMERA and RECORD_AUDIO (for optional live capture/lip-sync), foreground-service and notification permissions. For an image/video file-only first release, remove camera/microphone features and permissions entirely; request only the permissions strictly required for model download and user-visible background transfer. Use Android's system photo picker for media selection.
- The upstream manifest's INTERNET permission is expected for model download. A truly offline build would require shipping legally distributable model files and removing network code/permission; do not claim offline while the downloader remains.
These are release blockers, not completed mitigations. No APK has yet been produced or security-tested.

## Follow-up source audit: concrete findings (2026-11-30)
Reviewed the pinned `ModelDownload.kt` and Gradle configuration at upstream SHA `afe1467e4c50c05c401283caedd3795d9d2d88d1`.
Confirmed observations:
- The upstream app includes a user-selectable `hf-mirror.com` model source and persists that selection. This must be removed from our release build, not merely hidden in documentation.
- Model downloads use Hugging Face's mutable `resolve/main/` path. The manifest is parsed from the network response at runtime. Its declared SHA-256 values are therefore not a trust anchor for all downloaded models.
- The source pins SHA-256 values for a set of NSFW/content-gate models in app code. This is a positive integrity control for those specific files only; it does not authenticate the entire model manifest or all swap models.
- The downloader uses ordinary `URL` / `HttpURLConnection`; redirect destinations are not explicitly constrained by an application-level HTTPS host allowlist in the reviewed code. The CDN redirect is described in source comments. The derivative must validate final URL scheme and host and fail closed on any unexpected redirect.
- Gradle plugin and dependency repositories are `google()`, `mavenCentral()`, and `gradlePluginPortal()`; app dependencies are versioned in the app module. This is useful provenance information but not a complete dependency lock/verification policy.
- In the reviewed Gradle module, local prebuilt native libraries can be staged and used. For our release, disable that path and compile native libraries from pinned source in CI; never import opaque prebuilt .so files.
Scope limitation: this is a targeted source review of the listed files at the pinned commit, not a complete malware audit of every Kotlin/C++ source, dependency, model file, or built APK. No dynamic analysis, network capture, independent malware scan, or device install test has been performed.


## Follow-up source audit: video pipeline and media-file handling (2026-11-30)
Reviewed additional Kotlin sources at upstream SHA `afe1467e4c50c05c401283caedd3795d9d2d88d1`: `VideoSwapper.kt`, `VideoFrames.kt`, and selected media import/lifecycle paths in `MainActivity.kt`.

### Positive controls observed
- Video decoding is streamed through `MediaExtractor` / `MediaCodec`; it does not intentionally load the entire decoded video into one bitmap array.
- The encoder checks device-reported AVC size/rate capabilities and clamps output dimensions/bitrate before starting.
- Audio-copy failure is logged while preserving the already encoded video, rather than discarding all video work.
- The source uses the Android content picker for normal media import and copies selected items into app cache/private storage for path-based decoders.
- `VideoFrames.sample` has a bounded frame count (default 64), and its documented contract treats zero decoded samples as unknown rather than safe.

### Release-blocking issues / hardening required
1. **Codec/resource cleanup is not uniformly protected by a function-wide `finally`.** The video loop allocates extractor, decoder, encoder and muxer resources. The normal completion path releases them, and one early no-frame path has explicit cleanup, but exceptions from frame conversion, native processing, encoder feeding, muxing, or cancellation-related operations can leave some resources unreleased and may leave a partial output file. Refactor ownership into a single `try/finally` cleanup path; make each release idempotent/safe and delete incomplete output on failure.
2. **Global tracking state can remain set on the no-frame early-error path.** `NativePipe.setTrackPeriod(trackPeriod)` is called before decode. In the explicit `!muxing` branch the code releases media objects and throws before the normal trailing `NativePipe.setTrackPeriod(0)`. This can leak a video-only optimization setting into a later preview/run. Reset it from the same unconditional `finally` block.
3. **Image-plane lifetime is not exception-safe in sampled-frame decoding.** `VideoFrames.sample` closes the output `Image` after YUV conversion and invokes the callback, but an exception during conversion/callback can bypass `image.close()`. Use `try/finally` around every acquired output image and ensure output buffers are released in a corresponding `finally`.
4. **Media imports have no explicit byte-size / duration guard in the reviewed copy paths.** Target video, voice audio, driver video and source images are copied from picker streams without an application-level maximum byte count in the inspected functions; source-image preservation also calls `readBytes()`, allocating the entire file in memory. This creates avoidable memory/disk-exhaustion risk when a user selects an unexpectedly huge or malformed file. Add streaming copies with per-media byte caps, free-space checks, cancellation, and clear errors; avoid `readBytes()` for unbounded input.
5. **Temporary media lifecycle needs a full audit.** Fixed cache names such as `target.mp4` and `voice.audio` are reused. Confirm every failure, replacement, cancellation and app-exit path removes stale files and that concurrent jobs cannot overwrite each other's inputs. Use unique per-job directories/files and explicit cleanup ownership.

### Scope and decision
These are source-level observations from the listed functions, not proof of an exploitable vulnerability. No malicious media fuzzing, codec stress testing, dynamic analysis, APK scan, or device test was performed. Do not transplant the upstream video pipeline unchanged into a release. Prioritize exception-safe codec/image cleanup, unconditional native-state reset, and bounded streaming imports before any integration.


## Follow-up source audit: optional HTTP/LAN API (2026-11-30)
Reviewed `ApiService.kt`, `ApiServer.kt`, and the manifest at upstream SHA `afe1467e4c50c05c401283caedd3795d9d2d88d1`.

### Important security finding
The upstream app contains a built-in HTTP API on TCP port 8760. It defaults to loopback when started in local mode, but has an explicit LAN mode that binds to `0.0.0.0`. The source comment explicitly states that there is **no authentication token**. When LAN mode is enabled, any device able to reach the phone's port can call the API endpoints, upload a source face and target media, and request face swaps. The service is started by an explicit app action and is `exported=false` as an Android service, but that does not protect the network socket once it is listening.

The API source does route source and target media through the content gate, and the server has request-size limits (64 MiB for in-memory bodies; 512 MiB for streamed video). Those are useful controls, but they do not authenticate clients or protect traffic confidentiality. The API uses plain HTTP, including its LAN URL. A device on the same network could potentially inspect or interfere with requests/responses, and an unauthorised LAN client could consume CPU, memory, storage, and processing time. The server has a two-thread worker pool and a 120-second socket read timeout; these are not substitutes for authentication/rate limiting.

### Decision for this derivative
- **Remove the HTTP API and its service from the first release** (including the manifest service declaration, API start controls, and any auto-restore path), unless remote control is an explicitly required feature.
- If remote control is later required, do not expose an unauthenticated HTTP listener. Require strong per-install random credentials, explicit per-session LAN opt-in, authenticated requests, TLS or a secure authenticated tunnel, strict request/body/time limits, and a visible stop control/notification. Never place a reusable secret in a URL or log.
- Test that the listener is absent when the feature is disabled and after process death/reboot; inspect actual bound interfaces and network traffic on device.
- Keep the system picker/local-only file workflow as the initial supported interface. Do not claim that the upstream app is network-silent: model downloads and this optional API are distinct network surfaces.

This is a concrete design-level exposure in the upstream code, not a claim that a particular user has been attacked. The LAN mode is user-selectable and not shown to start automatically in the inspected service path. No network penetration test or runtime socket test was performed. Treat the API as a release blocker until removed or redesigned and independently tested.


### Additional API implementation risks found in the same pinned source
A closer read of `ApiServer.kt` found two more concrete hardening issues in addition to the unauthenticated LAN listener:

1. **Concurrent video-upload file collision.** The server uses a two-thread worker pool. `readRequest()` writes every incoming `/swap_video` body to the same cache path, `api_in.mp4`, before the request reaches `withPipeline()` and obtains the serial pipeline guard. Two simultaneous uploads can therefore truncate/interleave/replace the same file before either swap starts. The output is also a shared fixed path, `api_out.mp4`. The pipeline guard serializes inference, but it does not protect the earlier upload write. Use a unique unpredictable per-request temporary directory/file, bind its lifecycle to that request, and clean it in `finally`; use a unique output file too.

2. **Compressed-image dimensions are not bounded before bitmap allocation.** The HTTP body has a 64 MiB byte cap, but `decode()` passes the complete byte array to `ImageDecoder.decodeBitmap()` without an explicit maximum width, height, or pixel count in the reviewed function. A small compressed image can expand to a very large bitmap and trigger excessive heap use or process termination. Check image dimensions before full decode, enforce conservative width/height/pixel limits, and decode with a bounded target size where appropriate. Also guard the later `width * height` / pixel-array allocations against integer overflow and memory exhaustion.

These findings reinforce the decision to omit the API entirely from the first derivative release. They are source-review findings only; no concurrent-upload reproduction, crafted-image test, fuzzing, or runtime exploit test has been performed.


## Native backend separation for the MediaTek build (2026-11-30)
Reviewed the pinned upstream native dispatcher and build files: `ffnn.cpp`, `ffnn_qnn.cpp`, `ffqnn.cpp`, `ffnn_ncnn.cpp`, `ffpipe.cpp`, `ffjni.cpp`, and `CMakeLists.txt`.

### Confirmed architecture
- The ncnn backend already implements the model operations needed by this path and can run CPU/NEON or Vulkan. It is the relevant backend for Dimensity 1200 / Mali-G77.
- The generic dispatcher in `ffnn.cpp` still has QNN as its default backend and calls QNN functions. Its Auto mode tries QNN first, then ncnn.
- The current CMake target always compiles `ffqnn.cpp` and `ffnn_qnn.cpp`, and includes QNN headers. Enabling `FF_NCNN` adds ncnn; it does not remove the QNN dependency.
- Therefore a MediaTek-specific build cannot be achieved safely by only setting `FF_NCNN=ON`. A QNN-free build variant needs a deliberate dispatcher/build change: select ncnn as the only backend, provide clear failure behaviour for unsupported QNN requests (or compile-time exclusion), remove QNN source/header requirements from that target, and retain the ncnn CPU fallback.
- The existing ncnn backend's automatic Vulkan check compares YOLOFace output against CPU and can fall back to CPU when it disagrees. Keep this behaviour; do not force Vulkan on Mali before testing on the target phone.
- The inspected native sources do not establish that the Mali Vulkan driver on this specific Redmi K40 Gaming is correct or fast. That remains a device-test requirement.

### Integration constraints
1. Create a dedicated MediaTek CMake target/configuration rather than editing the Qualcomm-capable build in place.
2. Make backend selection explicit and deterministic for this build; do not let Auto attempt to load Qualcomm QNN libraries on a MediaTek phone.
3. Ensure every QNN symbol is conditionally excluded or stubbed at the dispatcher boundary, and verify the final link has no QNN headers or QNN shared-library dependency.
4. Keep ncnn CPU as the guaranteed baseline. Treat Vulkan as optional and retain the upstream detector agreement check and CPU-pinned content-gate/enhancer stages.
5. Add CI checks that inspect the APK/native library contents and fail if QNN libraries, QNN skeletons, or unexplained native binaries are packaged in the MediaTek variant.

### Scope
This is a source/build-architecture finding from the pinned upstream commit, not a completed CMake patch. No native compilation, link test, APK inspection, or on-device benchmark has been performed.


## JNI/backend selection audit: QNN-free means more than a CMake switch
A follow-up review of the pinned upstream `ffjni.cpp` and `NativePipe.kt` found additional QNN coupling that a MediaTek-only build must address:

- `ffjni.cpp` directly includes `ffqnn.h`; the JNI exports `probeTier`, `probeTierChain`, `probeFp16`, and `probeDeviceInfo` call QNN runner functions directly. Merely excluding `ffqnn.cpp` / `ffnn_qnn.cpp` from CMake will therefore leave unresolved symbols or compilation failures unless those QNN-specific JNI paths are conditionally compiled or replaced with explicit non-QNN responses.
- The generic `probeTierChain` has a QNN fallback branch after attempting the backend seam. A MediaTek-only build should return the ncnn model-set identifier directly and must not fall through to a fabricated Hexagon tier.
- `NativePipe.initEx` still accepts `libDir` and `skelDir`, and `ffpipe::Pipeline::init` receives them. In an ncnn-only build those arguments may remain ABI-compatible but must be unused; the UI/downloader must not attempt to stage QNN libraries or DSP skeletons.
- The Kotlin surface exposes QNN-only probes as well as shared runtime selection. The derivative must either hide/disable QNN-only UI and download flows at build time or make those calls return a documented "not applicable" value. Do not report a QNN probe failure as an unsupported phone.
- `probeBackend` and `probeDeviceInfo` both initialize the generic backend; for the dedicated MediaTek build the backend choice should be compile-time ncnn-only, not environment-driven Auto. The backend report should identify ncnn and whether Vulkan is available/accepted by the detector check.

### Required shape of a safe MediaTek variant
1. Add a dedicated CMake option such as `FF_MEDIATEK_ONLY`, requiring `FF_NCNN=ON`.
2. In that configuration compile `ffnn_ncnn.cpp`, `ffnn.cpp`, and the shared pipeline/JNI sources, but exclude `ffqnn.cpp` and `ffnn_qnn.cpp`; do not add the QNN include directories.
3. Add a compile-time dispatcher path in `ffnn.cpp` that defaults to `Backend::Ncnn`, rejects explicit QNN requests cleanly, and makes Auto resolve directly to ncnn without referencing QNN symbols. Preserve the normal dual-backend build unchanged.
4. Guard the QNN-specific include and JNI probe implementations in `ffjni.cpp`; return explicit not-applicable values for tier/fp16/HTP probes, and make `probeTierChain` return only the ncnn variant. Keep shared `probeBackend`, `runtimeNote`, and `hasNcnnBackend` working.
5. Update the Kotlin model downloader and settings so this variant fetches only the ncnn model manifest and never offers QNN tier controls.
6. Add compile/link tests for both the existing dual-backend build and the new ncnn-only build. Inspect exported JNI symbols and the packaged APK to ensure no QNN implementation, skeleton, runtime .so, or proprietary Qualcomm binary is present.

This is a more complete integration specification based on source inspection. It is not yet a code patch and has not been compiled or run. The upstream project already contains a non-Qualcomm ncnn route; the work here is to make a clean, minimal, deterministic MediaTek-only derivative rather than fork the inference pipeline unnecessarily.


## Release-gate tool added
Added `tools/audit_face_swap_mediatek_apk.py` as a standard-library-only static APK packaging check. It lists packaged native shared libraries and fails when known QNN/Qualcomm/Hexagon runtime, DSP, or skeleton artifact names appear. It can also require that native libraries are present.

Usage once a candidate APK exists:

```bash
python3 tools/audit_face_swap_mediatek_apk.py path/to/candidate.apk --require-native
```

This tool is deliberately narrow: a PASS means only that the scanned ZIP paths did not match the current forbidden-name list. It is not a malware scanner, does not inspect native machine code or prove source provenance, and does not replace dependency/license review, APK signature verification, dynamic testing, or a device test. No APK was available to scan when this tool was added.


## Source-level pre-build guard added
Added `tools/check_face_swap_mediatek_source.py`. It checks that the upstream Android CMake, dispatcher, and JNI files contain the dedicated `FF_MEDIATEK_ONLY` build marker, and flags obvious QNN include/source-list coupling that has not been guarded.

Usage after obtaining the pinned upstream source tree:

```bash
python3 tools/check_face_swap_mediatek_source.py path/to/facefusion-mobile/work/android
```

This guard is intentionally fail-closed and heuristic. It is not a C++ parser; a PASS does not prove preprocessor correctness, absence of indirect QNN references, successful linking, or a safe APK. The actual upstream source tree still needs the conditional CMake/JNI/dispatcher patch and a real arm64 build. This tool has not been run against a patched tree because no such integrated tree exists in this branch yet.


## Regression tests for the APK archive audit
Added standard-library unit tests at `tools/test_audit_face_swap_mediatek_apk.py` covering a nominal arm64 native-library path, QNN library detection, Hexagon skeleton detection, an APK with no native libraries, and a corrupt ZIP.

Run from the repository root:

```bash
python3 -m unittest tools/test_audit_face_swap_mediatek_apk.py -v
```

The test fixtures are synthetic ZIP entries (not real APK/ELF binaries). They verify the archive-name detection logic only; they do not validate Android packaging, ABI compatibility, native library contents, signatures, or runtime safety.


## Continuous integration for the static audit
Added `.github/workflows/face-swap-audit.yml`. On relevant pushes and pull requests it uses Python 3.12 to byte-compile the audit scripts and run the APK-audit unit tests. It has read-only repository permissions and does not build or publish an APK.

A green result from this workflow would validate only these Python checks. It would not validate the Android app, native C++ build, APK contents, model files, or compatibility with the Redmi K40 Gaming. The workflow has been committed but its GitHub Actions run has not yet been observed.


## Draft MediaTek CMake patch (2026-11-30)
- Added `patches/facefusion-mobile/0001-mediatek-only-cmake.patch`, targeting the pinned upstream CMake file. It introduces `FF_MEDIATEK_ONLY`, requires `FF_NCNN=ON`, excludes `ffqnn.cpp` and `ffnn_qnn.cpp`, and removes the QNN include directory from this variant.
- This is a **draft patch artifact**, not an applied upstream source integration. It has not been applied with `git apply`, configured with CMake, compiled, or linked.
- It must be paired with guarded QNN references in `ffnn.cpp` and `ffjni.cpp`. The current dispatcher defaults to QNN and has unconditional QNN calls in release/execute/output/device-info paths; JNI also exports QNN-specific probes. Excluding QNN translation units alone will fail to compile/link.
- Next native patch must: default MediaTek-only builds to `Backend::Ncnn`; reject explicit QNN selection; compile out every QNN include/declaration/call; make QNN probe JNI methods return a clear unsupported result (without loading QNN); retain the ncnn probe path; and preserve the normal dual-backend build when `FF_MEDIATEK_ONLY=OFF`.
- Do not treat this patch as a usable build recipe until the paired dispatcher/JNI changes and an actual CMake+NDK build pass.


## Dispatcher/JNI integration analysis (2026-11-30)
- Added `patches/facefusion-mobile/0002-mediatek-ncnn-dispatcher-draft.patch` as an abbreviated review fragment only. **It is not valid `git apply` input and must not be represented as an applied source patch.**
- Added `patches/facefusion-mobile/MEDIATEK-DISPATCHER-JNI-PLAN.md` with the required conditional compilation and JNI behavior, based on the pinned upstream source.
- Key JNI QNN touchpoints: `probeTier`, QNN fallback in `probeTierChain`, `probeFp16`, and QNN hardware section of `probeDeviceInfo`. `probeBackend` should remain backend-neutral through the dispatcher.
- The first CMake patch is also a draft proposal; neither patch has been applied to the upstream checkout or built. There is no confirmed compiler result.
- Required next step: produce proper line-numbered, apply-ready diffs against the exact pinned SHA, then run Android CMake/NDK builds for both MediaTek-only and ordinary dual-backend variants.


## Dispatcher reference implementation (2026-11-30, follow-up)
- Added `patches/facefusion-mobile/reference/ffnn.cpp.mediatek-reference.cpp`: a complete transformed copy of the pinned upstream `ffnn.cpp` with `FF_MEDIATEK_ONLY` guards around QNN declarations, initialization, dispatch, and metadata calls.
- This is a **reference source artifact**, not yet installed into an upstream checkout. It has not been compiled, and it does not prove the CMake/JNI integration is complete.
- It deliberately rejects an explicit QNN backend request in MediaTek-only mode and maps Auto to ncnn. This avoids accidentally masking a bad caller request.
- Next verification remains: compare against the pinned file, apply it in a clean upstream checkout, finish JNI/CMake guards, and compile both the MediaTek-only and normal variants.


## JNI, CMake and Gradle reference files (2026-11-30, follow-up)
- Added `patches/facefusion-mobile/reference/ffjni.cpp.mediatek-reference.cpp`. In MediaTek mode it returns the ncnn variant, reports FP16 as unknown, and reports backend/GPU state without invoking QNN probes. Original JNI behavior remains in the non-MediaTek branch.
- Added `patches/facefusion-mobile/reference/CMakeLists.txt.mediatek-reference.txt`. It omits `ffqnn.cpp` and `ffnn_qnn.cpp`, omits QNN include directories, and requires `FF_NCNN=ON` when `FF_MEDIATEK_ONLY=ON`.
- Added `patches/facefusion-mobile/reference/build.gradle.kts.mediatek-reference.txt`. It introduces a `-PmediatekOnly=true` build switch, skips mandatory QNN staging in that mode, passes the CMake flag, requires staged ncnn, and excludes QNN runtime .so files from APK packaging.
- These are reference copies, not yet applied to the upstream checkout. No Gradle, CMake, Kotlin, C++ or APK build has been run. The Kotlin model downloader/settings still need a review to ensure no QNN tier/model downloads or UI controls are exposed in the MediaTek variant.
- Before release, inspect all APK native libraries and assets; packaging exclusions and source-level guards are not substitutes for an APK audit.


## Kotlin model selection and build variant (2026-11-30, follow-up)
Inspection of the pinned upstream confirms it already publishes a separate ncnn model block (`ncnn_preview`) and its downloader understands the logical `ncnn` variant. The Android app also already has ncnn param/bin filename mapping. This avoids inventing a new model format or downloading Qualcomm context binaries for a MediaTek phone.

New reference artifacts:
- `reference/ModelPaths.kt.mediatek-reference.txt`: forces `backend()` and `tierChain()` to resolve to ncnn in the MediaTek-only build; ignores any stale saved QNN runtime preference and pins the native backend to ncnn.
- `reference/build.gradle.kts.mediatek-reference.v2.txt`: adds `BuildConfig.MEDIATEK_ONLY`, adds `-PmediatekOnly=true`, skips QNN staging only for this build, passes `FF_MEDIATEK_ONLY=ON`, requires staged ncnn, and excludes QNN runtime .so packaging.
- `0003-mediatek-kotlin-runtime-selection.patch`: hides the runtime-switch UI in a single-backend MediaTek build while leaving ncnn GPU/CPU controls available.

The existing downloader's `manifestFor("ncnn")` path resolves the `ncnn_preview` manifest block, then SHA256-verifies downloaded files. The ncnn model map already contains YOLOFace, 2DFAN, ArcFace, swapper, and NSFW gate names. Optional model availability remains governed by the upstream manifest.

Caveats:
- These files are reference copies/patch fragments; they have not been merged into the upstream source tree.
- The Gradle reference still needs review against the project's full packaging configuration and a real Gradle sync/build.
- A source-level assumption that Mali-G77 Vulkan works is not a benchmark. GPU auto-detection/correctness must be tested on the actual Redmi K40 Gaming; CPU fallback should remain available.
- The existing upstream optional LAN HTTP API remains a security concern and should be disabled/removed in a privacy-first first release, as noted above.


### Native dispatcher isolation follow-up
Added `patches/face-swap-dimensity1200/reference/ffnn.cpp.mediatek-reference.v2.cpp`, based on the pinned upstream dispatcher. In MediaTek-only mode it defaults to ncnn, maps Auto directly to ncnn, rejects explicit QNN initialization, and compiles out QNN calls in open/release/execute/shape/name/device/variant dispatch. This is the missing link between excluding the QNN translation units in CMake and avoiding unresolved QNN symbols from the shared dispatcher.

CMake reference revisions are retained for review history. The latest is `patches/facefusion-mobile/reference/CMakeLists.txt.mediatek-reference.v4.txt`: it declares `FF_NCNN` before validating the MediaTek-only dependency and corrects the stale source-list comment (the target has six shared translation units, not four). The v3 file remains as the previous revision; v4 is the preferred reference to review.

Static inspection of the dispatcher reference shows QNN-specific calls remain textually present only inside `#ifndef FF_MEDIATEK_ONLY` sections. This is not a preprocessor or compiler test; a real NDK build is still required to prove the guard boundaries and link result.


### CMake reference review (2026-11-30)
- Added `CMakeLists.txt.mediatek-reference.v4.txt`. It places the `FF_MEDIATEK_ONLY`/ `FF_NCNN` dependency check after the `FF_NCNN` option declaration, so the check reads the declared cache option rather than relying on an earlier undefined variable lookup.
- Corrected the copied upstream comment that described the shared native target as four objects; the actual target list has six shared translation units before backend-specific sources.
- This is still a reference configuration only. It has not been applied to the pinned upstream checkout, run through CMake configuration, compiled, or linked.

## CMake reference ordering cleanup (2026-11-30)
- Corrected `patches/facefusion-mobile/reference/CMakeLists.txt.mediatek-reference.v3.txt`: the `FF_MEDIATEK_ONLY=ON` requires-`FF_NCNN=ON` validation now appears immediately after the `FF_NCNN` option declaration, rather than before it.
- This is a source-clarity/configuration-order cleanup only. It does not change the intended target sources or prove the CMake file configures successfully.
- The reference CMake still has not been applied to the pinned upstream checkout or tested with Android CMake/NDK. The next meaningful integration step remains generating exact apply-ready diffs for the pinned upstream SHA and then running both ncnn-only and ordinary dual-backend builds.

## Pinned-source patch generator (2026-11-30)
- Added `tools/generate_facefusion_mediatek_patch.py` to generate a conventional unified diff from the reviewed reference copies for `ffnn.cpp`, `ffjni.cpp`, `CMakeLists.txt`, `build.gradle.kts`, and `ModelPaths.kt`.
- The script refuses to run unless the supplied FaceFusion Mobile checkout is exactly pinned at `afe1467e4c50c05c401283caedd3795d9d2d88d1` and each of the five source files matches its recorded Git blob ID. This also rejects locally edited source files.
- Usage from the `tro-ly-ai` repository root:

```bash
python3 tools/generate_facefusion_mediatek_patch.py \
  --upstream /path/to/facefusion-mobile \
  --output /tmp/facefusion-mediatek.patch
```

- The Gradle reference sets `-PmediatekOnly=true` as the opt-in, requires staged ncnn, skips QNN staging, passes `FF_MEDIATEK_ONLY=ON` to CMake, and excludes QNN runtime `.so` files from APK packaging. It does not change the model manifest or downloader implementation.\n- The generated patch is an unapplied review artifact. Inspect it, run `git apply --check` in the upstream checkout, then apply only after reviewing every hunk. The generator does not patch Gradle configuration, the model downloader, API service, manifest, or UI, and it does not run CMake/Gradle or compile the app.
- No patch has been generated or applied in an upstream checkout in this environment. No native build or APK test has been performed.

### Patch generator integrity check refinement
- The generator now compares the Git object ID recorded in `HEAD:path` with the pinned blob ID, then separately rejects a dirty working-tree path. This avoids false failures caused by Windows CRLF checkout conversion while still refusing locally edited inputs.


## Native integration feasibility check (2026-12-01)

Inspected the pinned upstream Android native sources and this branch's actual CMake configuration.

### What is reusable, and what is not

- Upstream `ffnn_ncnn.cpp` is a real ncnn backend, not a stub. It maps YOLOFace, 2DFAN, ArcFace, HyperSwap, GPEN and NSFW model tensor names/shapes, supports NEON CPU and optional Vulkan, and contains a CPU-vs-GPU detector agreement check.
- Upstream's `CMakeLists.txt` builds `ffnative` from `ffjni.cpp`, `ffpipe.cpp`, `ffcv.cpp`, `ffqnn.cpp`, `ffaudio.cpp` and `ffportrait.cpp`. It enables ncnn only when `FF_NCNN=ON` and a locally staged `work/android/ncnn/lib/libncnn.a` exists. The staged ncnn tree is not committed to the upstream repository.
- The upstream JNI symbols use package/class names `com.facefusion.mobile.NativePipe`; this app's package is `vn.trolyai.app` and its native library is `trolyai_native`. Copying only `ffnn_ncnn.cpp` cannot work: it depends on upstream pipeline headers, model interfaces, JNI bridge and the exact model file naming/format.
- The upstream CMake target also compiles the QNN bridge and includes QNN headers even though the runtime is dynamically loaded. A Dimensity-only build needs an explicit QNN-free build variant or a reviewed matching header package.
- This app's existing CMake target is dedicated to llama.cpp/ggml. Replacing it with upstream CMake would break the assistant's native inference unless both libraries and all dependencies are integrated as separate, correctly linked targets.

### Decision for the next implementation stage

Do not transplant a partial native file or copy opaque prebuilt `.so`/static archives. The safe route is a separately pinned Face Swap module/build target with:
1. a reproducible ncnn source build for Android arm64-v8a (CPU NEON first; Vulkan optional);
2. a QNN-free native target and JNI package adapted to this app;
3. the complete upstream pipeline sources and their dependency/license inventory;
4. a pinned, authenticated model manifest and individually reviewed model licences;
5. compile tests before wiring the existing photo/video UI.

This check is source-level only. No Face Swap inference code was added, no model weights were downloaded, and no device performance or compatibility claim is made.

## Mali Vulkan self-test: limitation and acceptance criteria

The pinned upstream `ffnn_ncnn.cpp` GPU trust probe currently builds a deterministic synthetic tensor using smooth sine/cosine values, then compares the YOLOFace output from Vulkan and CPU using an SNR threshold. This is useful as a runtime smoke test for that exact synthetic input, but it is **not** a face-recognition accuracy test: it does not exercise real face textures, lighting, pose, occlusion, multiple faces, or the full face-swap pipeline. A passing probe must not be presented as proof that Mali-G77 Vulkan is production-safe.

Required device acceptance before enabling Vulkan by default:

1. Run a fixed, consented test set of real face photos on CPU and Vulkan, covering frontal/profile faces, different lighting, skin tones, image quality, and more than one face.
2. Compare detector boxes, landmarks, face count, confidence and downstream swap output; use documented tolerances rather than relying only on raw tensor SNR.
3. Repeat across cold start, warm start, low-memory mode and sustained runs after thermal load. Record GPU driver/build fingerprint and app/model hashes.
4. Verify the same photos complete end-to-end and export valid images. Any crash, NaN/Inf, missing face, false positive, or material output mismatch must disable Vulkan and retain CPU fallback.
5. Keep Vulkan opt-in/experimental until the real-image suite passes on the actual Redmi K40 Gaming. The synthetic upstream probe remains an initial smoke test only.

No test-set images or device measurements are currently available in CI; these checks require the actual target phone and consented sample media.


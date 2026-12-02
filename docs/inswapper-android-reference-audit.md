# Android INSwapper reference audit

Status: candidate implementation review only. Nothing from the reference repository has been copied into this app or validated on the Redmi K40 Gaming.

## Reference reviewed

Repository: https://github.com/Parasaran-Python/android-face-fusion

Files reviewed on its `master` branch:
- `FaceDetector.java`
- `FaceEmbedder.java`
- `FaceSwapper.java`
- `FaceFusionProcessor.java`
- `ImageUtils.java`
- `ModelDownloader.java`
- `ARCHITECTURE.md`
- `README.md`

The reference implements a different route from the currently documented FaceFusion AlphaFace route: SCRFD detector + ArcFace W600K R50 + INSwapper 128 + EMAP. This is a plausible Android CPU baseline because its pipeline and tensor preprocessing are laid out in Java, but it is not a drop-in verified implementation.

## What the reference gets structurally right

1. Separates detection, recognition/embedding, swapping, and paste-back into different classes.
2. Aligns the source face using five landmarks before ArcFace recognition.
3. Aligns the target crop separately to the 128x128 INSwapper template.
4. Applies a learned 512x512 EMAP transform to the identity embedding before INSwapper inference.
5. Uses ONNX Runtime Android and resolves the two INSwapper input names by tensor rank rather than relying on Java Set iteration order.
6. Includes an inverse-transform mask/blend stage rather than treating a landmark warp as the swap.

## Blocking issues found — do not copy blindly

### 1. EMAP fallback must fail closed

In `FaceSwapper.extractEmap()`, a missing or unreadable `emap.bin` causes the code to silently construct a 512x512 identity matrix and continue. That is not an acceptable production fallback: the learned INSwapper projection is part of the model contract. Our implementation must stop with a clear error unless EMAP is extracted from the exact selected INSwapper graph or supplied as a verified matching asset.

The identity-matrix diagnostic in the reference checks only a small 10x10 region; it is not a sufficient integrity check.

### 2. Model downloads are not cryptographically pinned

The reference downloader checks approximate minimum file sizes and supports resume, but does not pin SHA-256 hashes or verify the ONNX graph after download. Its Hugging Face URLs point to a mutable repository branch. Our model manifest must pin immutable revisions and expected SHA-256/length, write to a temporary file, verify it, then atomically promote it. Never run an unverified partial model.

### 3. SCRFD variants need exact decoder contracts

The reference detector has branches for 9-, 10-, and 6-output SCRFD graphs. The 10-output and 6-output branches have no landmark outputs according to the code's own comments. They therefore cannot supply the five points needed by its alignment path unless a separate validated landmark path is provided. The production manifest must select a graph whose five-point output and decoder have been tested together.

The detector's resize/padding and coordinate restoration are also implementation-specific. Port only after parity tests against the upstream Python implementation using fixed sample images and expected boxes/landmarks.

### 4. Embedding preprocessing must be pinned, not inferred

The reference ArcFace path uses 112x112 NCHW float with per-channel `(pixel - 127.5) / 127.5`. It normalizes the resulting embedding. The exact model input/output names, shape, RGB/BGR order, alignment template, and embedding normalization must be confirmed from the chosen ONNX graph and upstream model implementation. The source alignment template is not interchangeable with the target 128x128 template.

### 5. INSwapper graph and output must be inspected

The reference expects a 4D image input and a 2D 512-dimensional embedding input, with a 4D image output. Its image input is normalized as `pixel / 255`. Our app must inspect the actual graph's tensor names, element types, dimensions, output layout, and initializer used for EMAP before running inference. Do not rely on rank alone if a graph contains additional inputs.

### 6. Memory and latency are not established

The reference README estimates about 739 MB of model downloads and at least 1 GB free RAM. These are project estimates, not benchmarks on this user's Dimensity 1200 device. Full-resolution bitmaps, detector tensors, ArcFace, EMAP, INSwapper and blending buffers can create a much higher peak-memory requirement. Add bounded image decoding, explicit native/tensor cleanup, cancellation, and real device profiling before claiming support.

### 7. Multi-face behavior needs deterministic UX

The reference has several processing entry points and selection modes. Our first release should deliberately support one source face and one user-selected target face; reject ambiguous source images instead of silently choosing the first detected face. Multi-face replacement can follow after the single-face pipeline is stable.

## Recommended decision

For a working Android-first prototype, evaluate the reference INSwapper route as a separate candidate from FaceFusion AlphaFace. Do not mix AlphaFace's raw-embedding contract with INSwapper's EMAP projection. Choose exactly one route and pin all three model assets plus their preprocessing and license terms.

A minimal INSwapper integration gate is:
1. Immutable model manifest with hashes and license notices.
2. SCRFD five-point detector parity tests.
3. ArcFace aligned-crop and embedding parity tests.
4. EMAP extracted from the exact INSwapper graph and verified against a known reference.
5. INSwapper output parity test on a fixed aligned target/source pair.
6. Inverse affine paste-back test.
7. Android CPU inference test with measured peak memory, load time, inference time and thermal behavior.
8. Physical Redmi K40 Gaming test before publishing an APK as functional.

## Licensing

The reference README says its source is MIT licensed, while its downloaded InsightFace models are subject to separate non-commercial research terms. Personal use does not remove the need to comply with those model terms. Verify the exact license and allowed redistribution for every selected model/checkpoint. Do not bundle model weights in the APK unless redistribution is expressly permitted.

## Current app status

This audit does not change the app's runtime pipeline. The geometric OpenCV output remains disabled, the AI face-swap action remains unavailable, and no APK should be presented as a working Face Swap build until the gates above are met.

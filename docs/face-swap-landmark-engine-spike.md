# Face Swap engine spike: offline landmark-based baseline

Date: 2026-12-01

## Decision

Do not import FaceFusion Mobile wholesale yet. Its model weights have mixed license terms and its repository does not provide a single repository-level license file at the audited revision. Keep it as a technical reference until each code and model asset has a verified redistribution grant.

Build a small, isolated still-image baseline first using:
- MediaPipe Tasks Vision Face Landmarker on Android for face detection and 478-point facial geometry.
- OpenCV Android AAR (4.5.0 or newer; Apache-2.0) for geometric warping and seamless compositing.
- A CPU-first path for the first working version. Do not claim Vulkan acceleration for this pipeline until measured on the Mali-G77.

This is a classical landmark-warping swap, not a neural identity-transfer model. It is a useful end-to-end offline baseline, but it may look less realistic than FaceFusion/InsightFace-style neural swapping, especially with large pose, expression, lighting, or occlusion differences.

## Upstream API and model facts

- Google documents Android FaceLandmarker image mode using BaseOptions.setModelAssetPath, RunningMode.IMAGE, FaceLandmarker.createFromOptions, BitmapImageBuilder, and detect.
- The task returns 478 3D facial landmarks. This is sufficient geometry for an initial face-region warp and blend.
- The official Face Landmarker model bundle is hosted at:
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task
- A public mirror records the unmodified bundle as 3,758,596 bytes with SHA-256:
  64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff.
  Verify the digest against the downloaded bytes before loading; do not trust file name or HTTP status alone.
- MediaPipe Tasks Vision 0.10.21 is published as an Android AAR under Apache-2.0. OpenCV 4.5.0 and newer use Apache-2.0; the official OpenCV Android AAR is available from Maven Central.

## Proposed processing pipeline

1. Decode source and target images with bounded dimensions (start at 1024 px long edge).
2. Run Face Landmarker independently on both images; require exactly one confident face in each for v1.
3. Convert normalized landmarks to pixel coordinates, accounting for EXIF orientation before inference.
4. Build a Delaunay triangulation over the target face region and warp corresponding source triangles into target geometry.
5. Construct a conservative face-oval mask; preserve target hair, ears, and background where possible.
6. Blend with OpenCV seamless cloning; fall back to a feathered alpha blend if cloning fails.
7. Save to an app-private output file and return its URI/path to the existing Face Swap UI.
8. Release all MediaPipe and OpenCV native resources on success, cancellation, and failure.

## Acceptance tests before enabling the UI action

- No-face source or target returns a clear error, not a blank output.
- Multiple faces are rejected in v1 rather than silently swapping the wrong person.
- Portraits with frontal and moderate yaw pose produce a saved output without crash.
- Source and target originals remain unchanged.
- The app works offline after the model bundle is cached.
- Measure elapsed time, peak memory, output dimensions, and thermal behavior on the Redmi K40 Gaming (Dimensity 1200 / Mali-G77).
- Compare CPU-only behavior first. Vulkan is a separate later optimization and must have a real device benchmark.

## Known limitations / safety

- This baseline is not equivalent to a neural face-swap model and should be labelled as a geometric prototype until visual quality is accepted.
- Do not bundle or redistribute the model until the exact model-card terms and required notices have been checked and retained with the release.
- Only process images for which the user has permission and consent to perform the face replacement.
- The existing MobileI2V checkpoint is unrelated to this face-swap pipeline; it does not perform face replacement.

## References

- Google Face Landmarker Android guide: https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker
- MediaPipe Tasks Vision 0.10.21 artifact: https://mvnrepository.com/artifact/com.google.mediapipe/tasks-vision/0.10.21
- OpenCV license: https://opencv.org/license/
- OpenCV Android Maven distribution: https://opencv.org/opencv4android-usage-models/
- Model mirror and recorded SHA-256: https://huggingface.co/ipsilondev/mediapipe-face-landmarker

## Follow-up model and hardware review

A follow-up review of the FaceFusion Mobile model card confirms that its ncnn model set has only been exercised on a Snapdragon phone with the Qualcomm NPU disabled. That does not establish compatibility with a true non-Qualcomm device or Mali-G77 Vulkan. Its weights also have mixed terms (including Non-Commercial and ResearchRAIL), while the FaceFusion software has separate OpenRAIL-AS restrictions. Do not use this as a drop-in distributable model pack.

The public SimSwap repository is not a clean permissive alternative: its own README specifies CC-BY-NC 4.0 and academic/non-commercial use. A source-code licence alone would not grant rights to every pretrained weight or training asset.

Therefore the first implementation milestone remains the landmark-based CPU prototype. This avoids relying on the unverified ncnn model pack and produces a real, saved still-image result using a transparent classical geometry pipeline. It must be labelled as a geometric face composite, not a neural identity-transfer result. Neural model selection can resume only after a suitable weight licence and Android runtime are independently verified.

Additional references:
- FaceFusion Mobile model card: https://huggingface.co/AbrahamPJ/facefusion-mobile-models
- SimSwap licence and project: https://github.com/neuralchen/SimSwap

## Implemented Android milestone (2026-12-01)

The Android branch now contains the first executable landmark-analysis stage:
- Pinned MediaPipe Tasks Vision 0.10.21 and OpenCV Android AAR 4.10.0 dependencies.
- Added an app-private Face Landmarker model downloader. It checks the expected byte length and pinned SHA-256 before atomically promoting the file; a mismatch is rejected.
- Added CPU image-mode landmark analysis with EXIF orientation handling, bounded decode dimensions, and rejection of zero or multiple faces.
- Added Android bridge/UI actions to download the model and analyze both imported still images.
- A subsequent implementation now adds a CPU Delaunay triangle warp, a face-oval mask, OpenCV seamlessClone with a masked-copy fallback, an app-private JPEG result, and a bounded preview callback to the UI. Video frame replacement is still not implemented. GPU mode is not used by this still-image path.

The model file is downloaded by the user into app-private storage and is not bundled in the APK. The recorded checksum originates from the public model mirror cited above; the downloader fails closed if the live file differs. Verify this digest against Google's canonical model artifact again before a production release.

Build and device status must be recorded separately: source changes alone do not prove Gradle compilation or operation on a Dimensity 1200/Mali-G77 device.

## Still-image geometric composite implementation

The branch now contains `FaceSwapImageProcessor.kt` and connects it to the Android bridge:
- Builds a Delaunay subdivision from selected Face Landmarker points on the target face.
- Maps each target triangle back to the corresponding source landmark indices and warps source image triangles into target geometry.
- Builds a convex face-oval mask from the Face Landmarker oval points.
- Uses OpenCV `Photo.seamlessClone` to blend the warped face, with a masked-copy fallback if Poisson blending throws.
- Saves the full JPEG under the app-private `filesDir/face_swap/results` directory and returns a 512px-or-smaller preview to the WebView.

This is an initial algorithmic implementation, not yet a quality-validated face-swap feature. The output can be distorted for large pose/expression differences, partial occlusion, poor landmark fits, or mismatched lighting. The UI should be treated as experimental until compilation and device tests pass.

## Validation status

- Source code and bridge are committed on `feature/face-swap-dimensity1200`.
- OpenCV Java APIs used here are documented for the pinned 4.10.0 line, including `Subdiv2D.getTriangleList`, `MatOfFloat6`, and `Photo.seamlessClone`.
- Android Gradle build result for this implementation: pending verification.
- Runtime output on Redmi K40 Gaming / Dimensity 1200 / Mali-G77: pending device test.
- Still-image export from app-private storage to the public gallery is not implemented yet.

### Gallery export follow-up

The Android bridge now exposes an explicit "Lưu ảnh vào Thư viện" action for the latest generated still image. On Android 10+, it publishes the JPEG through MediaStore under `Pictures/TroLyAI` using the pending-item flow; if publication fails, the incomplete MediaStore item is deleted. The app-private original remains available independently. Android 9 and older are not supported by this gallery-export action yet.

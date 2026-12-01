# Face Swap AI redesign

## Implementation status (2026-12-01)

- ONNX Runtime Android dependency is present; `OnnxModelSession` can open a local ONNX file, validate exact input names, execute tensors, and report input/output metadata.
- The Android debug APK build and Mali Vulkan packaging validation passed in CI for commit `60a9c283f0b514cb32469409354e8702f6b79701`.
- No face-swap weights are bundled, no model-specific tensor adapter is implemented, and the neural engine is not connected to the image or video UI. This is runtime infrastructure only.
- Public Android model bundles found during research are mixed-license: common ArcFace/INSwapper weights are marked non-commercial, and some alternative swappers are research-only. A public repository or MIT-licensed wrapper code does not make its pretrained weights permissively licensed.
- Next gate: choose a model with documented rights for the intended distribution, or obtain written permission / train and validate an original model. Only then implement model-specific preprocessing, alignment, inference, inverse warp, masks, and compositing.

## Why the current processor is being replaced

The current FaceLandmarker + triangle warp + OpenCV seamless-clone path is a geometry/compositing prototype. It does not synthesize identity, and quality is expected to be poor for mismatched pose, expression, lighting, and face shape. Keep it only as a diagnostic/fallback path; do not present it as the primary face-swap engine.


## Proposed on-device image pipeline

1. Decode image and honor EXIF orientation; downscale only for detector input, preserve a separate full-resolution target for output.
2. Detect face(s) with a mobile detector (SCRFD-compatible ONNX is a candidate).
3. Align source face using 5-point landmarks.
4. Extract source identity embedding with a compatible ArcFace ONNX model.
5. Run an identity-conditioned swap model (INSwapper-compatible ONNX is the prototype candidate).
6. Inverse-transform the generated face into target coordinates.
7. Generate/erode/feather mask; color-match; blend at target resolution.
8. Optional restoration is a later feature, disabled by default on mid-range hardware.

## Model candidates and caveats

- SCRFD detector, ArcFace embedding, and INSwapper 128 form a known Android ONNX pipeline and have reference implementations. Approximate model storage from a reference project: detector ~16 MB, embedding model ~166 MB, swapper ~553 MB, plus EMAP.
- Model weights are not automatically free to redistribute. InsightFace model licensing has non-commercial/research restrictions and current upstream notes request contacting them for licensing/support for swap models. Keep weights out of the APK and do not mirror/redistribute them until their license is reviewed.
- The app should provide a model manager that downloads user-authorized model files, checks expected sizes and SHA-256 hashes, supports resumable download, and reports each model's status. Hashes must be sourced and verified, not invented.

## Runtime design for this device

Target: Redmi K40 Gaming (Dimensity 1200, ARM64, Mali GPU, 12 GB RAM).

- First working backend: ONNX Runtime Android CPU. Do not assume Qualcomm QNN/Hexagon support; this device is MediaTek.
- Benchmark CPU thread counts (1, 2, 4) and memory before adding an accelerator backend. NNAPI is optional only after model/operator compatibility is verified on this device.
- Keep ONNX sessions loaded and reuse them. Run models sequentially to limit peak memory; close tensors and bitmaps immediately.
- Keep detector input small; perform swap inference at the model's fixed input size and blend into the full-resolution target.
- Add diagnostic UI: model versions/status, input dimensions, selected face count, per-stage timings, backend, and actionable errors.

## Video-compatible architecture (not yet implemented)

The image pipeline should expose a reusable FaceSwapEngine that accepts a source identity embedding and a target frame, returns a processed frame plus face metadata. Video should call this engine frame-by-frame without reloading models.


1. Decode frames using MediaExtractor/MediaCodec; use a bounded queue.
2. Detect target faces initially and track them across frames (association using bounding-box overlap plus landmarks/embedding; reacquire after tracking confidence drops).
3. Smooth bounding boxes/landmarks and color statistics over time to reduce flicker.
4. Process each frame with the same image swap engine; release frame buffers immediately.
5. Encode with MediaCodec and mux original audio with MediaMuxer.
6. Offer cancellation, progress/frame count, output-size estimates, low-memory handling, and short-clip tests first.

## Acceptance gates

- AI image prototype: demonstrably uses identity-conditioned model inference (not triangle warp), with source/target distinction and clear errors.
- Quality: test frontal, slight yaw, different lighting, different face sizes, occlusion, glasses, and target resolution; compare outputs side-by-side.
- Stability: no leaks across repeated swaps; no OOM on device; CPU backend works without network after model download.
- Video prototype: 5-second 480p clip, one face, preserve audio, stable face across frames; then increase resolution/length/multi-face scope.

## Responsible-use and privacy safeguards

Use only faces with consent. Keep media and embeddings on-device; avoid uploading them. Add a visible synthetic-media disclosure/export option and check applicable model licenses before distributing model weights or the app.

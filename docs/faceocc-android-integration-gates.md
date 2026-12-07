# FaceOcc Android integration gates

## Decision

FaceOcc is an experimental visible-face segmentation candidate, not an enabled
production dependency. Do not download its weights into the APK or invoke it
from the image/video/GIF swap pipelines until every gate below is satisfied.

Canonical public model contract (FaceOcc v1.0.0):

- Source implementation revision inspected: `mertakinstd/FaceOcc@8d86c9a2c1a0094dbc1a1e5467413b49f8936b32`.
- Hugging Face model release revision: `mertakin/FaceOcc@056d92f`.
- U-Net with ResNet18 encoder.
- RGB input, 256 x 256.
- Convert pixels to [0, 1], then ImageNet-normalize:
  mean [0.485, 0.456, 0.406], std [0.229, 0.224, 0.225].
- One-channel 256 x 256 visible-face logits.
- Canonical evaluation uses the strict comparison `logit > 0` (equivalent to probability > 0.5); a zero logit is background.
- Checkpoint is distributed as SafeTensors, not ONNX.
- The visible-face target is 1; background and occluder are 0.

References:
- Model card: https://huggingface.co/mertakin/FaceOcc
- Implementation: https://github.com/mertakinstd/FaceOcc
- Original paper: https://arxiv.org/abs/2201.08425

The software release identifies an MIT license, but this does not grant rights
to redistribute third-party datasets, pretrained resources, or artifacts.
Preserve upstream attribution and review every artifact's terms separately.

## Current app compatibility

The Android app already has ONNX Runtime and a reusable OnnxModelSession.
That helper supports a single named FLOAT input and named FLOAT output copying,
and can prefer NNAPI with CPU fallback. Its provider description is not proof
that the graph actually executes on GPU/NPU.

This change adds experimental input/output adapters, JVM unit tests, and a
FaceOccSegmenter runtime wrapper around the existing OnnxModelSession.
The wrapper validates the named FLOAT tensor contract and can execute a
provided ONNX file. The pinned upstream SafeTensors checkpoint has now been
converted reproducibly to ONNX and numerically checked against PyTorch on a
deterministic synthetic tensor (see Current status). The model artifact is
still not bundled into the APK and the wrapper is not invoked by any existing
swap pipeline; this does not enable FaceOcc segmentation in the app.

## Required gates before integration

1. **Reproducible conversion**
   - Pin the exact upstream repository commit and model artifact revision.
   - Hugging Face's pinned v1.0.0 `model.safetensors` file page publishes
     SHA-256 `5d6d27a9cb221692425840a80eb4efc07e6245670b233e2eb618e83fd9b7caf6`
     for revision `056d92f`. Verify the downloaded bytes against this digest
     locally before loading weights; the remote metadata is not a substitute
     for hashing the actual downloaded file.
   - The exporter now requires `--expected-checkpoint-sha256`; it refuses to
     export if the expected digest is absent, malformed, or mismatched.
   - Load the SafeTensors checkpoint with the canonical architecture.
   - Export a fixed-shape ONNX graph with input [1,3,256,256] and output
     [1,1,256,256] (or explicitly document any verified exporter variation).
   - Record source revision, weight SHA-256, exporter versions, ONNX opset,
     ONNX file SHA-256, and conversion command.
   - Compare PyTorch and ONNX logits on a fixed, licensed validation corpus.
     Require a documented numerical tolerance and no NaN/Inf values.

2. **Preprocessing and alignment**
   - Confirm RGB channel order, ImageNet normalization, resize/crop, and
     landmark alignment against the canonical FaceOcc inference path.
   - Upstream `face_align/align.py` reduces 68 landmarks to five points,
     fits a similarity transform to its bundled 3D mean-face template using
     `POS`, and uses `scale = 116 / s` to place the face in a 256x256 crop.
     Its border handling reflects pixels and blurs the padded region.
   - The app currently uses `FaceAlignment.arcFace128Template` with SCRFD's
     five landmarks. These are not interchangeable just because both use five
     points: their target templates and resulting crop geometry differ.
     A dedicated FaceOcc alignment adapter must reproduce the upstream 3D
     template and POS transform, then pass crop/landmark overlay comparisons.
   - Do not assume the app's AlphaFace 256 crop is geometrically equivalent.
   - Compare masks on unoccluded faces and on hands, glasses, masks, scarves,
     microphones, profile poses, and low-light samples.

3. **Runtime and device**
   - Benchmark cold session creation, warm inference median/P95, peak memory,
     thermal behavior, and frame throughput on the Redmi K40 Gaming / Dimensity
     1200.
   - Test NNAPI and CPU separately. Record actual provider placement where
     observable; do not label a session GPU-accelerated based only on NNAPI
     preference.
   - Test sustained video runs, cancellation, and resource cleanup.

4. **Temporal and compositing safety**
   - Treat the output as a visible-face mask, not a face detector, identity
     verifier, or occluder classifier.
   - Preserve hands/objects in front of the face by suppressing replacement in
     predicted occluded regions.
   - Stabilize masks across frames without carrying stale masks across track
     loss or scene cuts.
   - Validate mask boundaries, feathering, pose changes, and A/V timing.
   - If mask confidence or alignment is uncertain, do not silently guess; retain
     the conservative export guard.

5. **Release and licensing**
   - Keep model download user-initiated, app-private, HTTPS-only, and
     SHA-256-pinned.
   - Include required MIT notice and FaceOcc paper attribution if distributed.
   - Review all separately licensed datasets and upstream assets; do not bundle
     training data.
   - Only enable the feature after unit tests, model parity tests, APK build,
     and real-device visual/performance validation pass.

## Current status

- Input adapter: experimental, not pipeline-integrated.
- Output adapter: experimental, not pipeline-integrated; threshold follows the upstream strict `logit > 0` comparison.
- ONNX conversion: completed in GitHub Actions run
  [47719387030](https://github.com/kcmarik555-maker/tro-ly-ai/actions/runs/47719387030)
  using the pinned exporter and CPU PyTorch/ONNX Runtime.
- Checkpoint bytes: downloaded from revision `056d92f` and locally verified
  against SHA-256
  `5d6d27a9cb221692425840a80eb4efc07e6245670b233e2eb618e83fd9b7caf6`.
- ONNX artifact: `faceocc-onnx-experimental`, 53,177,688 bytes;
  SHA-256 `2cd841ce0019d1fed5aaa122a743db5c97d25b5613ba98fccdb614a8168d9b57`.
  The artifact is retained in GitHub Actions for 14 days and is not bundled
  into the Android app.
- Numerical parity: PyTorch vs ONNX Runtime CPU passed on the deterministic
  synthetic tensor; maximum absolute logit error was `2.2649765e-06`, with
  `atol=1e-4` and `rtol=1e-4`. This verifies graph conversion, not semantic
  quality on real faces or occlusion examples.
- Real-image/corpus parity, crop alignment overlays, Redmi K40 Gaming runtime,
  memory, sustained video throughput, and visual occlusion validation remain
  pending.
- Redmi K40 Gaming validation: not yet performed.
- Production feature flag: disabled / absent.

## Experimental POS adapter added

- `FaceOccAlignment` implements the upstream five-point POS least-squares
  system with a Householder QR solver and produces the source-image to crop
  matrix, including the upstream y-axis convention and 116-pixel reference
  scale.
- `FaceOccCanonicalTemplate.meanFace5` bundles the exact five-point 3D
  mean-face values extracted from the pinned upstream MAT asset. Source MAT
  SHA-256: `53b83ce6e35c50ddc3e97603650cef4970320c157e75c241c844f29c1dcba65a`.
  Values retain the source float32 precision promoted to Double.
- `reduceMeanFace68()` also reproduces upstream reduction from 68 3D points:
  eye centres from indices (37,40) and (43,46), nose index 31, mouth corners
  49 and 55 (all indices are 1-based upstream). Both the reduction helper and
  bundled canonical values have unit tests. The adapter does not substitute
  an ArcFace/InsightFace 2D template. Its default overload uses the bundled
  canonical 3D asset.
- Synthetic geometry tests cover the fitted scale/translation, invalid
  landmark counts, non-finite coordinates, and rank-deficient templates.
- This is not yet a production crop path: image resampling parity, reflected
  border and blur parity, and real-image overlay comparisons still need
  validation. The mask warp is also experimental and not yet pipeline-integrated.

## Experimental visible-face mask refinement added

- `FaceOccMaskRefiner` combines the geometric Face Mesh alpha with the
  FaceOcc visible-face logits. It applies the upstream strict `logit > 0`
  foreground gate and multiplies surviving alpha by sigmoid confidence.
- This lets FaceOcc suppress face regions hidden by occluders while retaining
  Face Mesh as the geometric support boundary.
- JVM tests cover high-confidence preservation, non-positive suppression,
  confidence feathering, transparent input pixels, malformed buffers, and
  non-finite logits.
- The refiner is deliberately not connected to video yet: ONNX conversion,
  output parity, runtime performance, and real-device occlusion tests remain
  mandatory before enabling it.

## Experimental segmentation-mask warper added

- `FaceOccMaskWarper` implements inverse-mapped nearest-neighbour sampling
  for the one-channel segmentation mask, matching the upstream choice of
  Pillow `Image.Resampling.NEAREST` rather than reusing bilinear image
  interpolation.
- Out-of-source samples are zero-filled. The nearest-pixel tie rule was
  checked against Pillow with a half-pixel translation fixture.
- JVM tests cover identity preservation, half-pixel selection, zero fill,
  malformed buffers, and unsupported transforms.
- This is still a Kotlin implementation requiring broader fixture parity
  checks against Pillow before production use.

## Experimental crop warper added

- `FaceOccCropWarper` consumes the POS source-to-crop matrix and creates a
  256x256 BGR crop using inverse-coordinate bilinear sampling with
  BORDER_REFLECT_101-style edge reflection.
- It applies a 10x10 box blur only to the padded region, following the
  upstream FaceOcc crop policy. The blur uses reflected borders.
- JVM tests cover identity-transform interior preservation, constant-image
  stability through padding/blur, malformed buffers, and unsupported affine
  transforms.
- This is an experimental Kotlin approximation, not yet pixel-identical to
  OpenCV/Pillow. OpenCV's interpolation lookup/rounding and Pillow's nearest
  mask resampling still require fixture-based parity tests against the pinned
  upstream implementation. The exact 3D MAT template values are now bundled.
- The crop warper is not connected to the active AlphaFace or video pipeline.

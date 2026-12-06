# AlphaFace 256 upstream contract review

Date: 2026-12-04
Upstream reference: FaceFusion tag `3.9.0`
Reviewed upstream files:
- `facefusion/processors/modules/face_swapper/core.py`
- `facefusion/face_helper.py`
- `facefusion/face_masker.py`

## Contracts confirmed against upstream

The Android implementation's core model IO assumptions match FaceFusion's AlphaFace 256 configuration:

- Model type: `alphaface`
- Template: `arcface_128`
- Crop: `256 x 256`
- Mean: `[0, 0, 0]`
- Standard deviation: `[1, 1, 1]`
- Target tensor: BGR crop converted to RGB, divided by 255, then NCHW float32.
- Source tensor: raw 512D face embedding reshaped to `[1,512]`; AlphaFace does not use the normalized embedding branch used by some other swap models.

The current Android `AlphaFacePreprocessor`, `ArcFaceRecognizer.embedRaw`, and `FaceCropWarper` follow these contracts at source level. This is not a numerical equivalence test; the actual model graph and reference inference still need to be run.

## Important quality gap: face mask and paste-back

The current Android `AlphaFaceCompositor` uses a fixed blurred oval mask. FaceFusion's pipeline does not define one fixed oval as its only mask. It supports combinations of:
- box mask with configurable edge blur and padding;
- occlusion mask from an XSeg face-occluder model;
- area mask derived from 68-point landmarks;
- region mask derived from a face parser.

The selected masks are combined using their per-pixel minimum and then inverse-warped to the original frame for paste-back. This is materially different from the current fixed oval.

### Implementation direction

1. Keep the oval as a low-cost fallback only.
2. Add a landmark-area mask using the 68-point face geometry already available in the project, mapped through the exact frame-to-crop affine matrix.
3. Add optional face-parsing/occlusion models only after their model-weight licensing and runtime footprint are reviewed.
4. Expose quality/performance profiles: Fast (box/area), Balanced (area + parser), and Occlusion-aware (area + parser + occlusion), but do not claim the latter profiles are active until implemented and tested.
5. Build synthetic compositor tests for mask bounds, inverse affine mapping, clipping at frame edges, and alpha blending. Then compare final crops against FaceFusion outputs on consented test pairs.

## Alignment fidelity correction

FaceFusion 3.9.0 face_helper.py calls OpenCV estimateAffinePartial2D with method=RANSAC and ransacReprojThreshold=100 crop pixels before warping with INTER_AREA and BORDER_REPLICATE. Android already uses a deterministic similarity-transform RANSAC over all ten two-point samples and refits the best consensus set. Its previous default inlier threshold of 5.5 pixels was much stricter than upstream and could reject ordinary SCRFD landmark noise, changing crop geometry.

The Android default is now 100 crop pixels to match the upstream tolerance. The estimator remains a deterministic Kotlin approximation, not bit-for-bit OpenCV RANSAC; numerical parity still requires comparing affine matrices on the same landmark fixtures. A regression test verifies that modest landmark jitter is retained while a gross displaced landmark is rejected.

## Per-track temporal alpha-mask stabilization

- The video frame processor now keeps a `FaceMaskTemporalSmoother` per
  selected face track and applies it to the crop-aligned Face Mesh alpha mask
  immediately before compositing.
- Small per-pixel fluctuations are blended to reduce edge shimmer. Large
  changes are accepted immediately, so a newly appearing occluder does not
  leave a long-lived translucent trail.
- Mask history resets when a track is lost, a mask cannot be generated, or
  the track is released. This avoids carrying stale alpha geometry through
  occlusion gaps or track reassociation.
- JVM tests cover first-frame pass-through/copy isolation, small jitter,
  abrupt occlusion changes, track-gap reset, dimension changes, and empty
  masks.
- This stabilizes the existing Face Mesh mask only. It does not activate
  FaceOcc; FaceOcc inference, mask parity, and real-device performance gates
  remain open. The smoothing constants still require visual calibration on
  consented video footage before release.

## Release status

This review narrows the implementation contract and identifies the next quality work. It does not certify model inference, visual quality, device performance, or APK readiness.

## Resolve the alternative AlphaFace packaging discrepancy

A separate VisoMaster-Fusion integration documents a different distribution: a fused ONNX file named `alphaface_swapper_fused_norm.onnx`, an accompanying `emp.npy` 512x512 identity projection, and a pose-aware `arcfacemap` alignment template. That is **not** the model artifact pinned by this Android branch.

This branch deliberately pins FaceFusion `models-3.9.0/alphaface_256.onnx` (555,624,110 bytes, SHA-256 `efcca3ffa1c28b75a007f689b39f7d4716c02810e7fa72d892e175f0b058a2e2`). The matching FaceFusion 3.9.0 model metadata specifies `arcface_128`, 256x256, mean zero and standard deviation one. Its `prepare_source_embedding` branch for `alphaface` passes the raw 512D face embedding directly; it does not call the separate embedding-converter path used by Ghost. Therefore, do **not** add VisoMaster's `emp.npy` projection or `arcfacemap` crop to this model unless the model artifact itself is intentionally changed and the complete graph/preprocessing contract is revalidated.

The two implementations are evidence that AlphaFace can be packaged in materially different graph variants. The filename alone is not enough to identify the contract. The exact model URL, revision, byte count, SHA-256, graph metadata, and reference outputs must travel together.

Sources reviewed:
- FaceFusion 3.9.0 model configuration and `prepare_source_embedding`: https://github.com/facefusion/facefusion/blob/3.9.0/facefusion/processors/modules/face_swapper/core.py
- Alternative fused VisoMaster implementation notes: https://github.com/VisoMasterFusion/VisoMaster-Fusion/blob/main/docs/alphaface.md

This resolves the apparent source-embedding disagreement at the source-code level only. It does not replace inspection of the exact downloaded ONNX graph or numerical reference inference.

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

## Source-level limitation

FaceFusion's warp matrix uses OpenCV `estimateAffinePartial2D` with RANSAC. Android currently uses a custom least-squares similarity fit without a RANSAC outlier rejection stage. Keep this as a tracked fidelity difference; test noisy or partially occluded landmarks before deciding whether to port an equivalent robust estimator.

## Release status

This review narrows the implementation contract and identifies the next quality work. It does not certify model inference, visual quality, device performance, or APK readiness.

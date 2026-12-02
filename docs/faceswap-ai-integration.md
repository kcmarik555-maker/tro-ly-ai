# Face Swap AI integration contract

Status: research/implementation gate, not a completed engine.

## Current app state

The Android photo path currently runs MediaPipe Face Landmarker and OpenCV landmark warping/seamless compositing. That changes geometry but does not synthesize the source person's identity. The ONNX import screen only inspects graph metadata and runs zero-filled FLOAT smoke inputs. Neither path is an AI identity swap.

Do not route the production "Hoán đổi khuôn mặt" action to `FaceSwapImageProcessor` and label it AI. Keep the geometric prototype explicitly identified as such until the neural path is integrated.

## Candidate: FaceFusion AlphaFace 256

Upstream FaceFusion model metadata currently declares:

- Model key: `alphaface_256`
- Model type: `alphaface`
- Face-swapper graph: `alphaface_256.onnx` from FaceFusion `models-3.9.0`
- Crop size: 256 x 256
- Target crop normalization: RGB, divide by 255, mean [0,0,0], standard deviation [1,1,1], NCHW FLOAT
- Alignment template: `arcface_128`
- Model asset license: Non-Commercial

Upstream FaceFusion's swap call feeds two semantic inputs: `source` is the source identity embedding, and `target` is the aligned target-face crop. The AlphaFace branch uses the face embedding directly (reshaped to [1,-1]); it does not use the geometric landmark array as an identity vector. The graph's exact input/output names, element types, dimensions, and output layout must still be read from the actual ONNX file before coding against it.

## Two distinct AlphaFace packaging routes — do not mix them

There are now two independently documented routes in upstream projects:

### Route A: FaceFusion `alphaface_256.onnx`

- FaceFusion model metadata declares the AlphaFace ONNX file, 256x256 crop, `arcface_128` alignment template, RGB-to-NCHW FLOAT crop preprocessing, mean [0,0,0], standard deviation [1,1,1], and Non-Commercial model license.
- FaceFusion's inference code passes `source_face.embedding.reshape((1,-1))` directly for AlphaFace. It does not apply an INSwapper EMAP matrix or a Ghost/CrossFace converter in this branch.
- It still requires a compatible face-recognition encoder to produce the source identity embedding, and five-point face landmarks/alignment for the target crop. The existing MediaPipe 478-point landmarks are not a drop-in replacement for the five-point ArcFace alignment.
- Do not assume the graph's exact input dimensions/names/types from Python metadata; inspect the actual downloaded ONNX and pin the contract before inference.

### Route B: VisoMaster's fused AlphaFace package

- VisoMaster documents a different fused ONNX asset (`alphaface_swapper_fused_norm.onnx`, about 529 MiB) plus a separate `emp.npy` identity projection matrix and a W600K ArcFace encoder.
- That route documents pose-aware `arcfacemap` alignment and its own embedding projection/inference logic.
- This is not the same file or necessarily the same tensor contract as FaceFusion's `alphaface_256.onnx`. Do not pair the VisoMaster matrix, crop template, or preprocessing with the FaceFusion ONNX graph without explicit validation.

For this Android app, prefer Route A initially because its source embedding and crop preprocessing are explicitly visible in FaceFusion's core. Add a compatible ArcFace W600K R50 recognition model and a five-point detector/alignment path as separate components. Treat Route B as an alternative only if Route A proves unsuitable on Android and the full fused-model contract and licenses are verified.

## Recognition and detector contract from FaceFusion source

The current FaceFusion source defines the recognition asset as `arcface_w600k_r50.onnx` (InsightFace, Non-Commercial), with:

- Alignment template: `arcface_112_v2`
- Crop size: 112 x 112
- Pixel normalization: divide by 127.5, then subtract 1
- Channel conversion: RGB crop to BGR-to-RGB reversal as implemented upstream, then NCHW FLOAT
- ONNX input name in the upstream call: `input`
- Embedding output is flattened; FaceFusion also computes an L2-normalized copy, while AlphaFace's branch consumes the raw embedding.

FaceFusion's detector module provides SCRFD 2.5G and RetinaFace 10G models and returns five facial landmarks. Both model entries are marked Non-Commercial in its source metadata. The exact ONNX detector tensor names, output layouts, and decoding logic must be ported from the corresponding upstream detector implementation, not guessed from a generic SCRFD example.

This means the real FaceFusion route needs three model roles before face synthesis can run:
1. Five-point detector (SCRFD or RetinaFace) to get bounding boxes and alignment points.
2. ArcFace W600K R50 recognizer to produce the identity vector from the source face.
3. AlphaFace 256 swapper to synthesize the target crop.

MediaPipe Face Landmarker can remain for the old geometric prototype or later blending masks, but it is not a substitute for the five-point detector + ArcFace recognizer pair.

## Required end-to-end pipeline

1. Detect source and target faces and choose a face deterministically (for v1, largest face; reject ambiguous multi-face images or ask the user to select).
2. Obtain the source identity embedding using the exact compatible ArcFace recognition model and preprocessing expected by the upstream pipeline. MediaPipe Face Landmarker does not produce this embedding.
3. Align/crop the target using the upstream `arcface_128` five-point template and exact pixel conventions; do not substitute the 478-point MediaPipe landmark array without a validated mapping.
4. Prepare the target crop as RGB float NCHW with the AlphaFace normalization above.
5. Run the AlphaFace ONNX graph with the validated source embedding and target crop; validate output tensor shape/type and reject NaN/Inf.
6. Convert the generated face back to image space using the inverse affine transform, then mask/blend with the target image. Landmark warp alone is not a substitute for step 5.
7. Save the full-resolution output and report the selected face, model versions, execution provider, and any fallback honestly.

## Model compatibility and release gates

- Do not infer tensor names/shapes from the filename or from zero-input smoke tests. Capture actual ONNX metadata from the imported model and pin it in a model-contract test.
- Verify the ArcFace model's own license and exact embedding preprocessing. FaceFusion's asset-license page marks ArcFace Non-Commercial; AlphaFace is also marked Non-Commercial. Personal/non-commercial intent does not remove the obligation to honor each model's terms.
- The upstream AlphaFace research repository provides its own model and ArcFace checkpoint separately; its README describes downloading both. Do not assume that checkpoint is the same converted ONNX asset or that the FaceFusion ONNX file is self-contained.
- The 556 MB AlphaFace graph may have substantial peak RAM and CPU latency. Benchmark model load and a real face inference on the target Android device before claiming Dimensity 1200 support.
- CPU is the correctness baseline. Vulkan/GPU is not enabled for face swap merely because llama.cpp Vulkan libraries are packaged.
- A CI APK build is not device validation. No release APK should be sent until a real source/target photo test confirms identity transfer, output decoding/blending, and stability. Clearly disclose if physical Redmi K40 Gaming testing has not occurred.

## Upstream references

- FaceFusion model metadata and inference/preprocessing: https://github.com/facefusion/facefusion/blob/master/facefusion/processors/modules/face_swapper/core.py
- FaceFusion model licenses: https://docs.facefusion.io/introduction/licenses
- AlphaFace authors' research implementation and separate model/checkpoint instructions: https://github.com/andrewyu90/Alphaface_Official
- FaceFusion AlphaFace ONNX asset: https://huggingface.co/facefusion/models-3.9.0/resolve/main/alphaface_256.onnx

This document records verified integration requirements; it does not claim that the model has been downloaded, inspected, integrated, or run on Android.


## Asset provenance gate (checked 2026-12-02)

The public Hugging Face model page currently exposes the repository snapshot label `d7d7b8a` and lists `alphaface_256.onnx` as a 556 MB Xet asset. This is only a seven-character abbreviated revision displayed by the page, not the full immutable 40-character commit ID required by the Android catalog. The page's companion `alphaface_256.hash` is only 8 bytes (CRC32-style checksum), not a SHA-256 digest.

Therefore:
- Do not put `main`, a release label, or the abbreviated `d7d7b8a` into the catalog's `revision` field.
- Do not invent a SHA-256 from the 8-byte sidecar or treat it as a cryptographic integrity check.
- Before catalog admission, resolve the repository snapshot to its full commit SHA through the Hugging Face model API/Git metadata, record that exact SHA, download the ONNX file from that revision, and compute SHA-256 locally.
- Record the exact byte count from the downloaded file and inspect the actual ONNX graph. A web page's rounded 556 MB display is not an exact byte count.
- Keep the catalog entry unavailable until the full revision, byte count, SHA-256, and license review are recorded together.

FaceFusion's public license page lists ArcFace, SCRFD, and RetinaFace assets as Non-Commercial; its FaceFusion framework license does not override individual model-asset terms. The project is personal-use only, but the model catalog must still preserve these per-asset restrictions and must not bundle or redistribute weights unless the applicable terms explicitly permit it.

References:
- Hugging Face model repository snapshot: https://huggingface.co/facefusion/models-3.9.0/tree/main
- FaceFusion model license matrix: https://docs.facefusion.io/introduction/licenses
- FaceFusion 3.9.0 release introducing AlphaFace: https://github.com/facefusion/facefusion/releases


## AlphaFace ONNX asset and graph inspection (verified 2026-12-02)

A GitHub Actions runner resolved the Hugging Face model API metadata, downloaded the file from the full immutable revision, checked the exact byte count, and independently verified the SHA-256 with `sha256sum`. The same run loaded the graph with ONNX 1.19.0.

Verified asset:
- Repository: `facefusion/models-3.9.0`
- Full revision: `d7d7b8ae2d3dda1ac514df46c01881f0f220b192`
- File: `alphaface_256.onnx`
- Exact size: `555624110` bytes
- SHA-256: `efcca3ffa1c28b75a007f689b39f7d4716c02810e7fa72d892e175f0b058a2e2`
- Immutable URL: `https://huggingface.co/facefusion/models-3.9.0/resolve/d7d7b8ae2d3dda1ac514df46c01881f0f220b192/alphaface_256.onnx`

Observed ONNX graph contract:
- IR version 8; default-domain opset 17.
- Input `target`: FLOAT (ONNX element type 1), shape [batch, 3, 256, 256].
- Input `source`: FLOAT (element type 1), shape [batch, 512].
- Output `output`: FLOAT (element type 1), shape [batch, 3, batch, Divoutput_dim_3] as exposed by ONNX shape metadata. The dynamic output dimensions need runtime/reference validation before the Android postprocessor is implemented.
- 70 initializers and 1,528 nodes.
- A FLOAT initializer `ema.weight` has shape [512, 512]. Graph connectivity inspection confirms it is consumed by Gemm node `/ema/Gemm` together with `source` and `ema.bias`, producing `/ema/Gemm_output_0`. This is evidence that a 512-dimensional source embedding is projected inside the graph; it is not proof of numerical parity with FaceFusion or correctness of the full output path.

CI independently verified the downloaded bytes against the listed SHA-256 and exact size, then successfully parsed the graph. This is a model-file integrity and structural inspection result, **not** a successful inference or face-identity transfer test. The ONNX file remains a Non-Commercial asset; no model weights are bundled into the APK.

Next engineering gates:
1. Pin this verified asset metadata in the model catalog only after the per-asset license/redistribution review is recorded.
2. Resolve and verify the matching ArcFace W600K R50 and five-point detector assets independently.
3. Build a reference inference test with known source/target images and compare the output against FaceFusion before implementing Android crop/blend code.
4. Validate ONNX Runtime Android CPU support, peak memory, latency, and real photo inference on the Dimensity 1200 device.


## Recognition and detector ONNX assets (verified 2026-12-02)

The same CI job resolved the model repository metadata, downloaded both files from immutable revisions, checked exact byte counts, verified SHA-256 independently, and parsed both ONNX graphs.

### ArcFace W600K R50
- Repository: `facefusion/models-3.0.0`
- Revision: `728b9659bd9691bf32cbf7f61af478d94b7ba81e`
- Exact size: `174388474` bytes
- SHA-256: `f1f79dc3b0b79a69f94799af1fffebff09fbd78fd96a275fd8f0cbbea23270d1`
- Input: `input`, FLOAT, [dynamic batch, 3, 112, 112]
- Output: `output`, FLOAT, [1, 512]
- IR version 6; opset 15; 237 initializers; 130 nodes.

### SCRFD 2.5G
- Repository: `facefusion/models-3.0.0`
- Revision: `728b9659bd9691bf32cbf7f61af478d94b7ba81e`
- Exact size: `3295067` bytes
- SHA-256: `2c07342347cef21a619c49dd5664fb8c09570ae9eda5bff3e385c11eafc45ada`
- Input: `input`, FLOAT, [1, 3, dynamic height, dynamic width]
- Nine FLOAT outputs named `0` through `8`. Output shapes group into three [N,1] tensors, three [N,4] tensors, and three [N,10] tensors, consistent with score, box, and five-point landmark groups across three feature strides. This shape observation is not a decoder implementation; anchor generation, stride ordering, score activation, box/keypoint decoding, and NMS must still be matched to FaceFusion's exact SCRFD code.
- IR version 6; opset 15; 124 initializers; 161 nodes.

These results establish the three model files' immutable provenance, integrity, and graph I/O metadata. They do not yet establish license redistribution permission, runtime compatibility on Android, decoder parity, inference correctness, or device performance. FaceFusion's license matrix marks these model assets Non-Commercial; keep them user-downloaded unless redistribution terms are independently confirmed.


## FaceFusion reference preprocessing and SCRFD decoding notes

The implementation must match the upstream FaceFusion reference, not merely match tensor shapes:

- SCRFD detector input is restricted/resized to the selected detector resolution (640x640 is an available preset), placed at the top-left of a zero-filled canvas, converted HWC RGB to NCHW FLOAT, and normalized as `(pixel - 127.5) / 128.0`.
- SCRFD uses feature strides [8, 16, 32], three output groups (score, box, five-point landmarks), and two anchors per spatial location. For each stride, use output `i` as scores, `i+3` as box distances, and `i+6` as landmark distances. Multiply box and landmark distances by the stride, decode around the matching static anchors, filter by the configured score threshold, then map coordinates back through the resize ratios. Preserve FaceFusion's exact anchor ordering and NMS behavior when porting.
- ArcFace source recognition aligns the five detector landmarks to the 112x112 ArcFace reference points [(38.2946,51.6963), (73.5318,51.5014), (56.0252,71.7366), (41.5493,92.3655), (70.7299,92.2041)], warps to 112x112, converts RGB pixel values to FLOAT using `(pixel - 127.5) / 127.5`, transposes to NCHW, and runs input `input`. Its 512-element output is the raw source embedding; FaceFusion also calculates an L2-normalized copy for other swapper families, while the AlphaFace branch consumes the raw embedding.
- AlphaFace target crop must use the 256x256 `arcface_128` template and the exact RGB/NCHW FLOAT normalization declared in the model metadata. Its `source` input is [batch,512] and its graph contains the `ema.weight` Gemm projection; do not apply a separate INSwapper EMAP to this FaceFusion AlphaFace route.

These are reference-porting requirements, not yet implemented or validated in the Android application. Upstream code reference: https://github.com/facefusion/facefusion/blob/master/facefusion/face_detector.py and https://github.com/facefusion/facefusion/blob/master/facefusion/processors/modules/face_swapper/core.py.

# AlphaFace Android integration audit

Audit date: 2026-12-04
Branch: `feature/face-swap-dimensity1200`
Reviewed commit: `e7c2fa00fd33036b17b38f992db14644220253eb`

## What is now present in source

The branch has moved beyond the earlier OpenCV-only prototype. It now contains:
- A pinned AlphaFace 256 ONNX downloader with exact byte-count and SHA-256 verification.
- An ONNX adapter expecting named inputs `target` ([1,3,256,256]) and `source` ([1,512]), and output `output` ([1,3,256,256]).
- RGB/NCHW preprocessing and postprocessing.
- SCRFD detection and ArcFace raw source-embedding extraction.
- A stateful per-frame processor with target-face selection, ArcFace-assisted track association, and a feathered inverse-warp compositor.
- A still-image wrapper that reuses the same frame processor.

These are implementation components, not proof of a correct neural swap. The model has not yet been demonstrated with real consented inputs on the target phone.

## Critical validation gates before enabling the feature

1. **Verify the actual AlphaFace graph.** Run `tools/inspect_alphaface_onnx.py` against the exact downloaded file and retain the complete report. Confirm exact input/output names, tensor element types, shapes, opset requirements, and whether any identity projection is embedded in the graph. Do not infer this from a 512x512 initializer alone.
2. **Verify preprocessing against upstream.** Compare the Kotlin target crop and source embedding byte-for-byte/numerically with the pinned FaceFusion implementation. AlphaFace uses the raw ArcFace embedding according to FaceFusion's model-specific source-embedding path; do not substitute the normalized vector used for cosine similarity.
3. **Verify alignment and inverse warp.** The current implementation uses the ArcFace 128 template and a Face Mesh face-oval contour with a feathered alpha edge; the fixed oval remains a fallback only when Face Mesh is explicitly optional. The contour does not identify hair, glasses, hands, or other occluders. Compare against upstream mask/compositing behavior across frontal, profile, glasses, facial hair, occlusion, and different face sizes. Do not treat the contour mask as occlusion-aware.
4. **Run reference inference.** Use a known-good upstream reference output and a small set of consented test pairs. Compare numerical outputs and final crops; reject the integration if outputs are black, saturated, identity-inconsistent, or geometrically misaligned.
5. **Exercise failure and resource paths.** Test corrupt/truncated model files, interrupted downloads, low storage, missing model files, multiple faces, disappearing/reappearing tracks, overlapping faces, and repeated open/close cycles.
6. **Benchmark on the actual Redmi K40 Gaming (Dimensity 1200 / Mali-G77).** First establish a CPU correctness baseline. Record model load time, warm-up, per-stage latency, peak memory, thermal behavior, and sustained throughput. Vulkan remains disabled until a device-side self-test and CPU/GPU output comparison pass.
7. **Validate the end-to-end video pipeline.** Confirm the frame processor is actually connected to decoder and encoder, preserves source FPS/timestamps, audio, rotation and color metadata, handles cancellation, and uses bounded memory. A frame processor alone is not a completed video feature.

## Android acceleration status (2026-12-05)

The ONNX session now prefers Android NNAPI and falls back to a normal ONNX Runtime CPU session if NNAPI registration or session creation fails. Each model's diagnostic string reports the provider preference used at session creation. This is **not** proof that a model's operators execute on Mali-G77: NNAPI may partition supported operators across a device accelerator and CPU kernels, and actual placement depends on the Android vendor driver and model operators.

The app's separate llama.cpp Vulkan library does not accelerate SCRFD, ArcFace, or AlphaFace ONNX inference. Do not describe face swapping as Vulkan/Mali accelerated on the basis of that library being packaged.

Required device checks before claiming acceleration:
- Record the Android NNAPI device/driver and inspect ONNX Runtime profiling to establish which nodes are assigned to NNAPI versus CPU.
- Benchmark each model independently with warm-up and sustained runs on the Redmi K40 Gaming; compare against CPU-only output and latency.
- Check for unsupported operators, partition boundaries, compilation failures, accuracy drift, thermal throttling, and memory pressure.
- Keep CPU-only mode available as the correctness baseline. Do not enable FP16 relaxation until numerical and visual output comparisons pass.

Official references: [ONNX Runtime NNAPI Execution Provider](https://onnxruntime.ai/docs/execution-providers/NNAPI-ExecutionProvider) and [ONNX Runtime mobile deployment](https://onnxruntime.ai/docs/tutorials/mobile/). NNAPI is a dispatch interface, not a guarantee of a particular GPU.

## Licensing and distribution

FaceFusion identifies AlphaFace, SCRFD and ArcFace assets as Non-Commercial. This is compatible only with genuinely non-commercial use subject to each asset's full terms; it does not grant permission to sell the app or bundle/rehost weights freely. FaceFusion software has separate OpenRAIL-AS terms. Keep model files opt-in and downloaded from their authoritative source with pinned provenance and hashes. Do not bundle weights in an APK or publish a derivative APK until the source-code and every model/dependency term have been reviewed.

## Release gate

Do not label the feature as AI Face Swap, and do not issue a user-facing APK, until:
- the real AlphaFace model passes graph and reference-inference checks;
- a still-image swap produces a natural, identity-correct result on the target device;
- selected-face tracking remains stable through a representative short video;
- video export preserves audio and timing;
- CPU fallback, memory, thermal, cancellation, and privacy checks pass; and
- the build is reproducible and its APK provenance and SHA-256 are recorded.

The current commit is an advanced implementation draft, not a verified release.


## Actual ONNX graph audit and Android build (2026-12-06)

GitHub Actions run [47627566118](https://github.com/kcmarik555-maker/tro-ly-ai/actions/runs/47627566118), commit `f44cb5446b0770356d3123d172c4095006bb981a`, completed successfully:
- Android debug APK build and the repository's JVM unit-test step: success.
- Pinned AlphaFace model download, ONNX graph inspection, CPU smoke inference, and report upload: success.
- APK artifact was produced as a CI artifact; it is not a release candidate and is intentionally not distributed as a user-facing build.

The retained graph report confirms:
- Exact model: `alphaface_256.onnx`, 555,624,110 bytes; ONNX IR version 8, opset 17.
- Inputs: `target` float32 [1,3,256,256] and `source` float32 [1,512].
- Output resolves at runtime to float32 [1,3,256,256].
- The graph has 1,528 nodes and 70 initializers. The 512x512 `ema.weight` initializer is consumed by `/ema/Gemm`; its result flows through `ReduceL2` and `Div` before identity conditioning. Thus the Android caller must provide the raw 512D ArcFace embedding as FaceFusion does; the graph itself contains the projection/normalization path. Do not add a second external `emp.npy` projection to this pinned graph.
- CPU random-input smoke inference returned finite values (min 0.000104, max 0.999953; output shape [1,3,256,256]).

**What this closes:** exact graph metadata and basic CPU runtime execution are now verified for the pinned artifact.

**What remains open:** random-input smoke inference is not reference parity or visual validation. The graph audit does not prove correct identity transfer, realistic skin texture, mask quality, temporal stability, device speed, NNAPI/Mali placement, or successful full video export. Keep those release gates open until reference-pair comparison and tests on the actual Redmi K40 Gaming are recorded.

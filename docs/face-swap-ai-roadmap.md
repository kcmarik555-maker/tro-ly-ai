# Face Swap AI redesign

## Implementation status (2026-12-01)

- ONNX Runtime Android dependency is present; `OnnxModelSession` can open a local ONNX file, validate exact input names, execute tensors, and report input/output metadata.
- The Android debug APK build and Mali Vulkan packaging validation passed in CI for commit `60a9c283f0b514cb32469409354e8702f6b79701`.
- No face-swap weights are bundled, no model-specific tensor adapter is implemented, and the neural engine is not connected to the image or video UI. This is runtime infrastructure only.
- Public Android model bundles found during research are mixed-license: common ArcFace/INSwapper weights are marked non-commercial, and some alternative swappers are research-only. A public repository or MIT-licensed wrapper code does not make its pretrained weights permissively licensed.
- Next gate: choose a model with documented rights for the intended distribution, or obtain written permission / train and validate an original model. Only then implement model-specific preprocessing, alignment, inference, inverse warp, masks, and compositing.


## Model-adapter implementation gate (added 2026-12-01)

Before writing model-specific Kotlin/JNI code, the chosen model must have a version-pinned adapter contract. For every ONNX input/output record the exact node name, element type, rank, shape, layout, channel order, normalization range, resize method, landmark alignment convention, and semantic role (source identity vs target crop). Compare this contract against runtime metadata before inference; never infer it from a different model family.

The model package manifest must independently record upstream revision, file sizes, SHA-256 values, opset/export version, all companion files (including identity projection assets), and the license/terms for each weight file. A permissive source-code license does not grant rights to model weights. Unknown, research-only, or non-commercial-only weight terms block bundling and redistribution.

The adapter must separate source identity preparation, target crop preparation, inference, inverse warp, mask/compositing, and deterministic resource cleanup. It must report explicit errors for missing/invalid files, tensor-contract mismatch, no/ambiguous face, invalid outputs, and OOM; never silently fall back to geometric output while labelling it AI.

Acceptance tests before UI integration: wrong hash and missing companion file; wrong tensor name/type/rank/shape; fixed preprocessing fixtures; source-identity change test with target held constant; no-face/multiple-face/corrupt-image cases; repeated-run memory stability; offline inference; and real-device latency/thermal testing. Start CPU-only, benchmark 1/2/4 threads, and enable NNAPI/Vulkan only after operator coverage and numerical correctness are demonstrated on Mali-G77.

The above is a specification gate, not an implementation claim. No model has yet passed the rights review and no neural face-swap adapter exists.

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


## Android Vulkan APK build verification (2026-12-01)

GitHub Actions run [46639782284](https://github.com/kcmarik555-maker/tro-ly-ai/actions/runs/46639782284) completed successfully for source commit `541ab71b6df59f9c1096136b8b63c42546378088`.

Verified in the job log:

- `BUILD SUCCESSFUL` for `:app:assembleDebug`.
- APK archive contains `lib/arm64-v8a/libggml-vulkan.so` (45,889,104 bytes), `libggml-cpu.so`, and `libtrolyai_native.so`.
- Artifact `tro-ly-ai-debug-apk` uploaded successfully (artifact ID `15484438086`, 56,976,055-byte ZIP, 14-day retention).
- [Download artifact from Actions](https://github.com/kcmarik555-maker/tro-ly-ai/actions/runs/46639782284/artifacts/15484438086).

This proves build and APK packaging only. No Android device execution, Vulkan device enumeration, GPU inference, thermal stability, or Redmi K40 Gaming validation has been performed. The Mali Vulkan backend is for llama.cpp language-model inference; it is not the face-swap inference backend.

### Device smoke-test checklist

1. Install the APK on the Redmi K40 Gaming (Android 12) and launch the app; confirm no startup/native-library loading crash.
2. Run the existing llama.cpp model with CPU backend first and record model, context size, RAM use, and response speed.
3. Select Vulkan backend if the app exposes it; capture logcat showing Vulkan instance/device selection and that at least one model layer is offloaded to GPU. Merely seeing the Vulkan library in the APK is not sufficient.
4. Run the same short prompt on CPU and Vulkan; compare output validity, time-to-first-token, tokens/s, peak memory, and temperature over a sustained run.
5. Repeat after screen-off/background and after a cold restart; fall back to CPU if Vulkan crashes, hangs, or produces invalid output.
6. For Face Swap separately, current state remains geometric OpenCV prototype. Neural identity-transfer weights and model-specific inference adapter are not yet integrated.


## External implementation audit: FaceFusion-mobile-Clean (2026-12-02)

Reviewed public repository `vertalius/FaceFusion-mobile-Clean` as a potential implementation reference. It appears to contain a complete Android app/native pipeline rather than a small drop-in library: Kotlin app, JNI/C++ processing, media decode/encode, model download/configuration, and multiple inference paths. Its README claims offline photo/video swapping and non-Qualcomm Vulkan/CPU fallback, but those claims are upstream and are **not** verified on Redmi K40 Gaming / Mali-G77.

- Reference repository: https://github.com/vertalius/FaceFusion-mobile-Clean
- Treat as architectural reference, not a dependency or ready-to-copy implementation.
- Before adapting code, inspect the exact source license, model provenance and each model license, upstream commit, build reproducibility, runtime dispatch, and device-specific FP16/Vulkan behavior.
- Next technical evaluation should compare the model downloader/manifest, JNI boundary, target/source preprocessing and HyperSwap model contract, and video frame/audio pipeline against our current app. Do not import weights or code until license and provenance checks pass.
- No code, model weights, or runtime were integrated or tested by this audit.


## FaceFusion-mobile-Clean deeper source/build audit (2026-12-02)

Follow-up inspection of the upstream `vertalius/FaceFusion-mobile-Clean` repository found important integration blockers that the README headline alone does not reveal:

1. The README describes Qualcomm Hexagon NPU plus GPU/CPU fallback on non-Qualcomm phones, but its checked-in Android `BUILDING.md` documents a native build requiring Qualcomm QNN headers/runtime; its Kotlin/UI-only prebuilt-native path also requires `libffnative.so` and matching `libQnn*.so`. Those binaries/SDK inputs are intentionally absent from Git. This is not a reproducible drop-in build for our MediaTek CI environment.
2. The README reports a 10-second 720p clip at about 13 seconds on Snapdragon 8 Elite. This is an upstream claim for a different chip and cannot be projected onto Dimensity 1200 / Mali-G77.
3. The repository tree inspected did not expose a root `LICENSE` file. Absence of a visible license means we must not assume the application source is permissively reusable. Model weights and upstream FaceFusion model licenses also need individual review.
4. The app is a large integrated product (camera/live preview, audio, video, JNI, native runtimes and model downloads), not an isolated Face Swap engine. Porting it wholesale would introduce substantial unrelated code and dependencies.

Decision: keep this repository as a research reference only. Do not vendor code, native binaries, or weights. A viable MediaTek path must have a reproducible ARM64 CPU backend, verified model and code rights, a pinned model manifest, and device smoke tests. This narrows the previous candidate assessment: the claimed non-Qualcomm fallback is not enough evidence of a buildable, license-cleared Mali implementation.


## AlphaFace candidate audit (2026-12-02)

Reviewed the official upstream repository `andrewyu90/Alphaface_Official` after it appeared as a possible alternative to InsightFace INSwapper.

- Upstream source repository: https://github.com/andrewyu90/Alphaface_Official
- The checked-in source LICENSE is MIT (copyright 2026 Jongmin Andrew Yu).
- The README instructs users to download the swapper checkpoint and a separate ArcFace model from Google Drive. It does not publish a model-card or explicit license/redistribution terms for either weight file, nor verified SHA-256 values or a reproducible ONNX export.
- The repository's demo instructions are Python/PyTorch-oriented; this audit found no Android/ARM64/ONNX deployment path or Mali-G77 measurements.
- A downstream integration listing AlphaFace as MIT does not establish the license of upstream model weights. The ArcFace dependency is a separate asset and requires its own rights review.
- Decision: candidate for technical research only; do not bundle, mirror, or download weights into this project until the authors provide explicit written weight terms, provenance, stable checksums, and permission covering the intended distribution. Do not infer weight licensing from the MIT code LICENSE.
- Required next evidence: exact checkpoint filenames/versions, SHA-256, model architecture and tensor contract, ArcFace asset provenance/license, export procedure, and permission to redistribute or a documented user-supplied-only workflow.

References:
- Official README: https://github.com/andrewyu90/Alphaface_Official/blob/main/Readme.md
- Official code LICENSE: https://github.com/andrewyu90/Alphaface_Official/blob/main/LICENSE
- Paper: https://arxiv.org/abs/2601.16429

This is a source/README/license audit only. No AlphaFace code or weights were integrated, downloaded, or executed.



## GhostFaceNet / face-models audit (2026-12-02)

Reviewed `gitakoos/face-models` as a possible permissively licensed route after finding a GhostFaceNet ONNX export marked MIT.

- Upstream reference: https://github.com/gitakoos/face-models
- The repository describes `ghostfacenet.onnx` as a **face-recognition embedder** that outputs a 512-dimensional identity vector. It is not an identity-conditioned face-swap generator and cannot replace INSwapper/HyperSwap.
- The same v2 package includes `yolov5face.onnx` under GPL-3.0. The repository also documents OpenCV Zoo YuNet (MIT) and SFace (Apache-2.0) as prior detector/recognition models; these likewise do not generate a swapped face.
- The model files are published as release assets rather than committed in the source tree. The upstream README gives sizes and SHA-256 values, but a hash only verifies file integrity; it does not establish that the model performs face swapping.
- Decision: do not add GhostFaceNet, SFace, or the detector bundle as a face-swap engine. They may be useful in a separately scoped face-detection/recognition feature, but that would not solve the missing identity-transfer stage. Avoid importing the GPL detector into the current app without a deliberate licensing review.
- No assets were downloaded, integrated, or run in this audit.

References:
- Model roles, licenses, provenance, sizes and hashes: https://github.com/gitakoos/face-models
- Upstream GhostFaceNets project: https://github.com/HamadYA/GhostFaceNets

This closes one misleading candidate: a model that recognizes or embeds a face is not, by itself, a model that swaps a face.



## Identity-conditioned swapper licensing and deployment gate (2026-12-02)

A further review of current Face Swap projects confirms that the missing component is not another detector or embedding model: it is an identity-conditioned generator/sw​​apper, plus a compatible identity encoder and alignment contract.

### Findings

- InsightFace's current upstream README states that its source code is MIT, but pretrained models are for non-commercial research. Its 2025-11-24 note explicitly directs users to contact InsightFace for licensing of the INSwapper series and separately for open-source face-recognition models. Therefore the existing INSwapper + ArcFace pipeline remains technically plausible but is not cleared for bundling or distribution by the code license alone.
- The Android Face Fusion example documents the full technical chain (SCRFD detector, ArcFace 512-D embedding, INSwapper 128 generator and EMAP companion matrix) and downloads roughly 739 MB of models. It explicitly notes the models remain under InsightFace's separate non-commercial research terms. It is a useful implementation reference, not a license workaround.
- Ravana is MIT-licensed application code, but its own README says its default InsightFace models are non-commercial and HyperSwap is ResearchRAIL. A permissive wrapper does not change checkpoint terms.
- The browser-inswapper project similarly separates code from weights: INSwapper/ArcFace are InsightFace-restricted and HyperSwap is research-only. No weights ship with that package.

### Decision / next route

1. Keep the INSwapper architecture as a technical prototype candidate, but do not download, bundle, mirror, or distribute its checkpoints as though MIT covers them.
2. For a distributable APK, obtain written permission covering the exact swapper checkpoint, identity encoder, companion EMAP, redistribution method, and intended use; or select/train a complete alternative with explicit compatible terms for every weight.
3. If a user-supplied model workflow is explored, require the user to provide each file and its provenance/terms, verify pinned hashes and tensor contracts, and make clear that local file selection does not itself grant a license.
4. Do not substitute GhostFaceNet/ArcFace/SFace for the generator. Those are identity embedding models, not face synthesis models.
5. Once a legally usable model is identified, build a small offline CPU inference spike before any Mali/Vulkan work: load detector, encoder, swapper and EMAP; validate metadata; run one fixed source/target fixture; verify the output identity changes while target pose/background remain; record peak memory and latency on the actual device.

### Evidence reviewed

- InsightFace licensing and INSwapper licensing contact: https://github.com/deepinsight/insightface#license
- Android ONNX pipeline and model roles: https://github.com/Parasaran-Python/android-face-fusion
- Ravana code/weight distinction: https://github.com/mrigankad/Ravana
- Browser INSwapper model/license table: https://github.com/robert-schmidt/browser-inswapper

No weights were downloaded or executed, and no neural inference was added in this audit. This is a licensing and architecture decision, not a completed Face Swap feature.



## FaceFusion Mobile model-set and non-Qualcomm audit (2026-12-02)

Reviewed the current FaceFusion Mobile source description and its companion model repository after the previous licensing gate.

- The Android port claims a Vulkan fallback and CPU path for non-Qualcomm devices, but this is not evidence of compatibility or acceptable speed on Mali-G77. No Redmi K40 Gaming / Dimensity 1200 result was found in the reviewed material.
- Its companion Hugging Face model card explicitly labels the collection `mixed-per-model`. The swapper options include INSwapper (Non-Commercial) and HyperSwap (ResearchRAIL); ArcFace is also Non-Commercial. Other components have distinct terms, including GPL-3.0 for YOLOFace and MIT for 2DFAN4. The upstream FaceFusion application itself is OpenRAIL-AS.
- The repository describes which model sets are intended for non-Qualcomm execution and what has actually been run, but the existence of a "non-Qualcomm" bundle does not grant redistribution rights or establish performance on this specific Mali GPU.
- Therefore the non-Qualcomm bundle is useful as a technical reference for CPU/Vulkan operator coverage and packaging, not a legally cleared model source for this app. Do not copy its checkpoints into the APK or download them automatically.
- A model-license-safe route still requires an identity-conditioned swapper checkpoint and compatible identity encoder/companion assets whose terms explicitly allow the intended use. Detection/landmark models alone are insufficient.

### Next engineering task once model rights are resolved

Build a separate experimental model-validation harness (not wired to the production UI) that records model file hash/size, ONNX input/output names and shapes, operator support, CPU inference time, peak memory, and deterministic output checks. Run CPU first on the target device; only then test Vulkan and compare numerical output against CPU. Do not claim GPU acceleration from library presence alone.

References:
- FaceFusion Mobile Android port: https://github.com/vertalius/FaceFusion-mobile-Clean
- Companion model card and per-model license table: https://huggingface.co/AbrahamPJ/facefusion-mobile-models
- FaceFusion official model license table: https://docs.facefusion.io/introduction/licenses
- InsightFace model licensing notice: https://github.com/deepinsight/insightface#license

This is a repository/model-card review only. No third-party source, weights, or binaries were downloaded, built, or executed.



## Additional Android ONNX candidate review (2026-12-02)

Reviewed the recently updated `modtry11/Offline-face-swap` project as a possible shortcut for the missing neural pipeline.

- Its README describes a genuinely identity-conditioned pipeline (face detection, alignment, identity embedding, INSwapper inference, mask and blending), with still-image and video paths and ONNX Runtime Mobile. This is materially different from the current geometric warp in this app.
- However, it explicitly expects `inswapper_128.onnx` and InsightFace `buffalo_l` assets. The same README warns that model parsing is variant-specific and that production-quality detection/identity assets must be supplied. It does not provide a complete, pinned, legally cleared Android model package.
- The upstream InsightFace model terms remain a blocker: the code being open source does not convert INSwapper/ArcFace checkpoints into permissively redistributable weights. The candidate therefore does not remove the previously documented licensing gate.
- Its claimed video and memory-handling features are project claims, not independent benchmarks on this app or on the target Dimensity 1200 / Mali-G77 device. No speed, memory, thermal, or output-quality figures are transferred to our device plan.
- Decision: keep this repository as a pipeline reference only. Do not vendor its source or fetch its model files into the APK until source-code license, each model's provenance and exact weight terms, redistribution scope, and hashes are independently established. In particular, do not treat a generic project disclaimer as a model license.

The next safe implementation remains a model-independent ONNX diagnostic harness. It should report model input/output metadata and CPU execution measurements only after a user supplies a model with documented provenance and use rights. It must not infer that a model is a face-swap generator from its filename or tensor dimensions.

References:
- Candidate Android ONNX pipeline and its stated model prerequisites: https://github.com/modtry11/Offline-face-swap
- InsightFace model licensing and separate INSwapper licensing: https://github.com/deepinsight/insightface#license

No candidate code, weights, or binaries were downloaded, integrated, or executed in this review.



## Further swapper candidate and checkpoint-license audit (2026-12-02)

Reviewed current public documentation for Barrett FaceSwap and VFace to test whether either removes the identity-swapper model gate.

### Barrett FaceSwap

- The project documents a modular ONNX swap pipeline and a registry containing per-model license/commercial-use flags, alignment metadata, input sizes, and optional SHA-256 pins. This is a useful reference for a future model registry and consent/watermark safeguards.
- Its own documentation explicitly marks its built-in model choices as `commercial_use: false`, states that InsightFace pretrained weights are non-commercial research only, and says SimSwap is CC BY-NC 4.0. It does not ship weights.
- Its model doctor / hash verification is an integrity check, not a grant of rights. Do not import the repository's checkpoints or assume its MIT source license covers them.

### VFace (WACV 2026)

- The upstream repository states its source code is MIT, while the released checkpoint is CC BY-NC 4.0 and the Paint-By-Example-derived components retain OpenRAIL-M restrictions.
- The paper implementation is a diffusion-based video face-swap research pipeline, not a demonstrated lightweight Android/Mali ONNX package. Its checkpoint terms do not clear it for unrestricted distribution or commercial use.
- Keep it as research evidence only; do not bundle its checkpoint.

### Engineering decision

No candidate reviewed in this pass supplies a complete identity-conditioned generator + identity encoder + companion assets with clearly compatible rights for unrestricted APK redistribution. Continue to keep model weights out of the repository and APK until each exact file has documented provenance, version/hash, use rights, and redistribution permission.

Barrett's model registry design is a useful implementation reference. The new Android `OnnxModelDiagnostics` class is a first step toward model inspection, but it reports graph metadata only; it does not validate model semantics, run face-swap inference, or establish licensing.

References:
- Barrett FaceSwap model registry and weight-license disclosures: https://github.com/Barrett-QClabs/barrett-faceswap
- InsightFace model-license notice: https://github.com/deepinsight/insightface#license
- VFace implementation and checkpoint terms: https://github.com/Sanoojan/VFace

No external source, checkpoint, or binary was copied, downloaded, or integrated in this review.



## MobileFSGAN candidate audit (2026-12-02)

Reviewed the official `HoiM/MobileFSGAN` repository, README, and LICENSE to determine whether it can become the first on-device swapper without the InsightFace weight dependency.

### Findings

- The upstream **source code** is MIT-licensed (Copyright 2022 HoiM). This applies to the repository code, not automatically to any separately obtained or newly trained checkpoint.
- The README is a training-oriented research implementation. It explicitly asks users to implement their own dataset class and describes a five-field training sample contract (`Xs`, `Xt`, `GT`, `with_gt`, `src_as_true`); it does not provide a ready-to-download pretrained inference checkpoint or an Android inference package.
- The reported model sizes are approximately 10.2 + 4.9 MB for PyTorch, 15.0 MB for CoreML, and 14.8 MB for TNN. The README does not publish an ONNX artifact, ONNX export recipe, stable model hashes, or an Android/ONNX tensor contract.
- The documented development stack is PyTorch 1.6 / torchvision 0.7 / CUDA 10.2, and the training script uses DistributedDataParallel on four GPUs. That is a substantial training/export task, not a drop-in checkpoint for the current Android project.
- The fact that the source repository is MIT does not grant rights to any external training dataset, face images, identity assets, or weights supplied by third parties. A checkpoint trained by us would require a dataset with appropriate consent and rights, plus reproducible export and validation.

### Decision

Do **not** begin Kotlin integration or label MobileFSGAN as the chosen production model yet. It is a technically interesting lightweight research architecture, but the official repository does not currently provide the ready-made, versioned ONNX weights required for an immediate Android inference spike.

Keep it as the preferred *train/convert-from-source* research candidate only if we can obtain a properly licensed training dataset and a reproducible training environment. Before considering it usable, require:
1. Exact checkpoint provenance and SHA-256.
2. Written terms for the training dataset and resulting checkpoint.
3. A reproducible PyTorch-to-ONNX export, with opset and dynamic/fixed shape details.
4. CPU ONNX parity against the upstream PyTorch reference on fixed fixtures.
5. Real-device CPU latency and peak-memory measurements on Dimensity 1200 before any Mali/Vulkan optimization.

### Next engineering direction

Stop spending cycles on repeated model-name searches. The immediate useful code task is to strengthen the existing model-independent ONNX diagnostic path so a user-supplied, rights-documented model can be inspected and benchmarked without pretending it is a face swapper. It must explicitly distinguish detector, identity embedder, and identity-conditioned generator roles; tensor metadata alone cannot establish model semantics.

References:
- Official source and training instructions: https://github.com/HoiM/MobileFSGAN
- Official source LICENSE: https://github.com/HoiM/MobileFSGAN/blob/main/LICENSE
- Paper: https://arxiv.org/abs/2204.08339

This is a source/README/license audit only. No MobileFSGAN checkpoint was found, downloaded, converted, trained, or executed; no Android code or model weights were integrated in this audit.

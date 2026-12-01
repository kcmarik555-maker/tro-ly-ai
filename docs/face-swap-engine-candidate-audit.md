# Face Swap engine candidate audit — FaceFusion Mobile

Audit date: 2026-12-01
Reference source: AbrahamPaulJ/facefusion-mobile, pinned commit
afe1467e4c50c05c401283caedd3795d9d2d88d1 (v0.9.41).

## Hardware fit

- The reference app states Android 12 / API 31+ and 64-bit ARM support.
- Qualcomm Hexagon NPU is optional: non-Qualcomm phones use the Vulkan GPU + CPU path.
- This makes it a plausible candidate for Redmi K40 Gaming / Dimensity 1200 / Mali-G77, but does not prove this exact GPU/driver works.
- The reference README reports about 2 GB app memory for its regular GPU+CPU model set, or roughly half with Low memory mode at around three times slower. Must benchmark on the actual device; physical 12 GB RAM alone does not guarantee Android process headroom.
- Upstream GPU performance figures were measured on Snapdragon 8 Elite, not Dimensity 1200. Do not reuse those speed claims.

## Integration shape

The pinned reference contains a substantial Kotlin + JNI + C++ pipeline, video/audio handling, model download/integrity checks, and an optional ncnn backend. Its Android CMake links a native face pipeline; the current tro-ly-ai app's CMake/Gradle build is a separate llama.cpp assistant and does not contain that pipeline.

A safe integration should be staged:
1. Create an isolated build target or separate Android application module for the FaceFusion Mobile engine.
2. Reproduce its native build from source and pin the exact ncnn/toolchain inputs. Do not copy opaque prebuilt native libraries into the existing APK.
3. Validate model download manifests, SHA256 checks, model input/output contracts, and Vulkan self-test on the Dimensity 1200.
4. Add a minimal still-image swap end-to-end test before wiring the video decoder/encoder.
5. Integrate the tested Kotlin/JNI API with the existing picker UI; keep the UI's engine-unavailable state until tests pass.

## Licensing and redistribution blockers

The upstream repository metadata reports no repository-level license file at the pinned commit. Its README says it is built on FaceFusion under OpenRAIL-AS and that the model set is not uniformly permissive: it identifies GPL-3.0, Non-Commercial and ResearchRAIL model licenses. The model repository must be audited asset-by-asset, and the FaceFusion OpenRAIL-AS terms must be reviewed before copying, modifying, bundling, or redistributing source/models/APKs.

Therefore:
- Treat the upstream project as a technical reference, not as code that can automatically be copied into tro-ly-ai.
- Do not bundle model weights or publish a combined APK until all source and model redistribution/use terms are verified.
- Prefer an opt-in model download from the original source with hashes and clear license notices, if that is permitted by each model's terms.
- Preserve attribution and content-safety restrictions; require consent for real-person media.

## Follow-up scan: alternative public projects (2026-12-01)

A further scan did not identify a ready-to-integrate pretrained face-identity swapper with clearly permissive weights:

- MediaBox is MIT at the application-code level, but its own model table marks InsightFace MobileFaceNet and the optional Inswapper/ArcFace weights as non-commercial research. It is useful as an implementation reference, not a clean model source.
- VFace (WACV 2026) is diffusion-based and has a published checkpoint, but its README requires Linux + NVIDIA CUDA and the checkpoint is CC BY-NC 4.0. It is not a fit for Android/Mali or unrestricted redistribution.
- Public FaceFusion Mobile model bundles still mix GPL-3.0, Non-Commercial and ResearchRAIL assets. The existence of converted ONNX/ncnn files does not change their upstream terms.
- MIT-licensed wrapper repositories such as Barrett FaceSwap and Ravana explicitly state that their bundled/default model choices are not commercially licensed. Their source code is not evidence that the weights are free to redistribute.

References:
- https://github.com/akram0zaki/mediabox
- https://github.com/Sanoojan/VFace
- https://huggingface.co/sutv/facefusion-mobile-models
- https://github.com/Barrett-QClabs/barrett-faceswap
- https://github.com/mrigankad/Ravana

Engineering decision:
1. Do not import these projects or download their weights into the APK as a shortcut.
2. Keep the current geometric OpenCV implementation clearly labelled as a basic preview, not AI identity replacement.
3. Continue with a model-pluggable ONNX runtime only after a written license grant or a genuinely permissive, technically compatible pretrained swapper is identified.
4. For the target Mali device, require a CPU reference run before any Vulkan optimization; desktop CUDA benchmarks are not evidence of Android performance.

## Follow-up: ONNX Android port and CrossFace candidate (2026-12-01)

Two additional leads were checked:

1. `Parasaran-Python/android-face-fusion` is a useful ONNX Runtime Android reference. Its README documents a complete SCRFD → 5-point alignment → ArcFace → EMAP → INSwapper pipeline, including tensor normalization and inverse blending. However, it explicitly says its SCRFD/ArcFace/INSwapper weights are InsightFace non-commercial research assets. The MIT source licence does not grant rights to those weights. Do not copy its model download URLs or ship its weights as a permissive solution.
2. FaceFusion's current asset licence table lists `CrossFace` with OpenRAIL-M, unlike INSwapper (Non-Commercial) and HyperSwap (ResearchRAIL). This makes CrossFace a candidate worth investigating, not a cleared asset: OpenRAIL-M has use restrictions, and the reviewed mobile model catalog does not establish an Android/Mali-compatible CrossFace conversion, immutable artifact, or verified input/output contract.

Next technical investigation before coding:
- Confirm CrossFace's exact upstream model card, license text, model file, input/output graph, and inference dependencies.
- Check whether an official ONNX export exists and whether its architecture/operators are supported by ONNX Runtime Android.
- Benchmark memory and CPU latency on the Dimensity 1200 using a small still-image proof of concept.
- Do not replace the existing processor or expose an "AI swap" button until a verified model and successful device test exist.

Sources reviewed:
- https://github.com/Parasaran-Python/android-face-fusion
- https://docs.facefusion.io/introduction/licenses
- https://huggingface.co/AbrahamPJ/facefusion-mobile-models

## Decision

Proceed with a small feasibility spike on the non-Qualcomm ncnn/Vulkan path only after the license review. First acceptance target: one 512px still-image swap on the actual Redmi K40 Gaming, with correct face detection, no crash, and a saved output. Video is a later milestone. No claim of Face Swap support until this passes.

## Additional verification: actual ncnn hardware coverage and model terms

Follow-up review of the upstream model repository `AbrahamPJ/facefusion-mobile-models` found an important limitation: its own model card says the ncnn set has only been run on a Snapdragon phone with the NPU disabled. That is not equivalent to a non-Qualcomm Mali device. Therefore neither the upstream README nor the model card establishes working ncnn/Vulkan behavior on Dimensity 1200 / Mali-G77.

The upstream model card lists the following terms for the converted assets:
- YOLOFace: GPL-3.0
- ArcFace: Non-Commercial
- HyperSwap 1a: ResearchRAIL
- GPEN enhancer: Non-Commercial
- Wav2Lip: Non-Commercial
- 2DFAN4: MIT
- NSFW checker: Apache-2.0
- LivePortrait components: MIT

These are model/asset terms, not a blanket licence for the Android app source. The FaceFusion software is separately distributed under OpenRAIL-AS with use restrictions. The FaceFusion Mobile repository at the pinned revision has no repository-level LICENSE file, so its app-specific source redistribution terms remain unresolved. A model's permissive licence does not override another model's restrictions.

Consequences for this project:
1. Do not bundle or redistribute the upstream model set in this app.
2. Do not assume the full ncnn pipeline can be used in a redistributed APK simply because ncnn itself is open source.
3. Before importing upstream source, obtain a clear licence grant or written permission for the app-specific source and review the FaceFusion OpenRAIL-AS obligations.
4. Treat the ncnn/Vulkan route as unverified on Mali-G77. The first device experiment must include a real-photo CPU baseline and a GPU-vs-CPU output comparison on the Redmi K40 Gaming.
5. A legally clean alternative requires selecting independently licensed models suitable for commercial or personal redistribution, checking each weight and conversion, and building a compatible pipeline around those assets. This is a separate engineering path, not a quick substitution.

References reviewed:
- https://huggingface.co/AbrahamPJ/facefusion-mobile-models
- https://github.com/AbrahamPaulJ/facefusion-mobile
- https://github.com/facefusion/facefusion/blob/master/LICENSE.md


## Follow-up: FaceFusion Mobile model bundle deep check (2026-12-01)

A newer public model-card revision for `sutv/facefusion-mobile-models` gives a more concrete non-Qualcomm path than the earlier audit had established:

- The bundle provides an `ncnn/` set (~604.1 MB) intended for non-Qualcomm phones, with Vulkan GPU execution and CPU fallback. It contains YOLOFace detection, FAN2D landmarks, ArcFace 512D recognition, HyperSwap 256x256, and optional enhancement/lip-sync/LivePortrait models.
- However, the same model card explicitly says the ncnn set has only been run on a Snapdragon phone with its NPU disabled. It has not been demonstrated on a phone that actually lacks a Qualcomm NPU. Thus its “for every other phone” packaging claim is not a Mali-G77 compatibility test.
- The reported ncnn speed (325 ms per 720p frame) was also measured on a Snapdragon 8 Elite with NPU disabled. It must not be projected onto Dimensity 1200.
- The model card gives per-asset terms: YOLOFace GPL-3.0, ArcFace Non-Commercial, INSwapper Non-Commercial, HyperSwap ResearchRAIL, GPEN Non-Commercial, Wav2Lip Non-Commercial, 2DFAN4 MIT, NSFW checker Apache-2.0, and LivePortrait components MIT. These are mixed model terms; they do not create a blanket permission to redistribute the full bundle.
- FaceFusion's upstream application source separately carries OpenRAIL-AS restrictions. The bundle's existence therefore does not solve source or weight licensing.

This improves the technical candidate ranking but does not clear the implementation for this repository. The practical next experiment, if model-use terms are acceptable, is an isolated ncnn/Vulkan proof of concept on the actual target device, with CPU fallback and a correctness comparison. Do not replace the current processor or claim Mali support before that test succeeds.

Sources:
- https://huggingface.co/sutv/facefusion-mobile-models
- https://github.com/facefusion/facefusion/blob/master/LICENSE.md

## CI verification

The Android debug APK workflow for commit `317b6b31af48cf294101538f9d7e0a96d7728b78` completed successfully (run 46634665228). The build, Android project validation, Mali Vulkan packaging check, and APK upload steps all succeeded. This verifies the current app builds and packages its existing Mali Vulkan backend; it does not verify any Face Swap neural model or ncnn pipeline.

## Correction: CrossFace is not a standalone face swapper (2026-12-01)

Inspection of FaceFusion's actual face-swapper model registry and inference code resolves the earlier CrossFace ambiguity:

- `crossface_simswap.onnx` is registered as an `embedding_converter` paired with the separate `simswap_256` (or unofficial 512) face-swapper model. It is not itself the image-to-image face-swapper.
- FaceFusion also pairs `crossface_hififace.onnx` as an embedding converter with the separate HiFiFace swapper.
- The SimSwap model metadata is Non-Commercial; the unofficial HiFiFace entry has an Unknown licence. Therefore the CrossFace converter's OpenRAIL-M label alone does not provide a complete, cleared swap pipeline.
- The implementation explicitly runs the converter on a source face embedding, then passes the resulting embedding plus target crop into the selected swapper. A converter-only integration cannot produce a swapped face.

Updated decision: remove CrossFace as a standalone candidate. It may only be considered as one component of a complete SimSwap/HiFiFace pipeline after the paired swapper's licence, architecture, and Android/Mali execution have independently passed review.

Source code inspected:
- https://github.com/facefusion/facefusion/blob/master/facefusion/processors/modules/face_swapper/core.py

## Follow-up: isolate the first ncnn feasibility test (2026-12-01)

The latest public FaceFusion Mobile model card confirms the ncnn model set is intended for non-Qualcomm devices and uses Vulkan with CPU fallback, but also explicitly says ncnn has only been executed on a Snapdragon with its NPU disabled. It is therefore a valid experiment candidate, not evidence of compatibility with Mali-G77. The reported 325 ms/frame result is from Snapdragon 8 Elite and is not a Dimensity performance estimate.

A practical proof-of-concept should not import the entire FaceFusion Mobile app. It should be an isolated Android test module or standalone test APK with these gates:

1. Download only the minimum model files needed for detection, landmarks, recognition and one swapper; validate every byte count and SHA-256 against a pinned manifest.
2. Start with ncnn CPU-only execution on one 512px still image. Record model load time, peak process memory, per-stage latency, detected face count, and output image.
3. Run the same frame on Vulkan only after CPU succeeds. Compare face detections and swap output against CPU; if detector results disagree or Vulkan produces invalid tensors, automatically retain CPU.
4. Test portrait/landscape EXIF, small/large faces, multiple faces, and no-face input. Do not connect the experimental path to the production UI until all pass.
5. Only after still-image acceptance, add video decode → sampled frames → swap → encode, with bounded frame queues and audio passthrough.

Important legal gate: the currently documented default bundle includes GPL-3.0 YOLOFace, Non-Commercial ArcFace/INSwapper, and ResearchRAIL HyperSwap, plus separate OpenRAIL-AS app restrictions. Do not bundle these assets into a distributable APK or treat the source app as freely reusable. A personal-use-only local experiment still needs to respect each upstream licence and use restrictions.

Source reviewed: https://huggingface.co/sutv/facefusion-mobile-models

## Follow-up: commercial SDK alternative (2026-12-01)

A vendor option was checked to distinguish the open-weight route from a commercially licensed route:

- Amigo AI advertises a commercially licensed, on-device SDK and per-session pricing. Its public SDK reference says Android API 26+ is planned with TensorFlow Lite/GPU at 256x256, but explicitly labels Android support as "coming soon"; the currently documented released integration is iOS/CoreML. The vendor landing page likewise describes Android as "Soon".
- Therefore Amigo is not an immediately integrable Android solution for this branch and cannot be treated as tested on Dimensity 1200. It may be revisited only after the vendor releases an Android binary/API, confirms supported MediaTek/Mali devices, and provides contractual terms for distribution and offline operation.
- This is the first public lead in this scan that explicitly claims commercial SDK licensing, but it is proprietary and not a drop-in free model. Do not add its API key, SDK stubs, or network-dependent initialization to the app before Android availability and terms are verified.

References:
- https://sdk.amigoai.io/
- https://github.com/AmigoAIAdmin/amigo_sdk_reference

Decision: keep the current ONNX CPU feasibility path as the open integration route, but do not substitute non-commercial InsightFace weights or an unreleased proprietary Android SDK. The immediate blocker remains a model with verified rights plus a reproducible Android inference test.

## Follow-up: AlphaFace candidate — code and weights are separate (2026-12-01)

AlphaFace is a more interesting technical candidate than the earlier InsightFace default path, but it is not yet a cleared drop-in model:

- The official `andrewyu90/Alphaface_Official` repository has an MIT LICENSE for its source code. Its README separately instructs users to download `alphaface_demo.pt` and an ArcFace model from Google Drive; the README does not state a license for either weight file. The code license must not be assumed to cover those checkpoints.
- The official repository has an open issue (#3, opened 2026-10-24) explicitly asking the authors to clarify whether the demo checkpoint, `emp.npy`, and a converted ONNX file are permitted even for personal non-commercial research. At the time of this audit, the issue has no maintainer answer. This is evidence that weight terms remain unresolved, not a grant of permission.
- FaceFusion's current face-swapper registry contains an `alphaface_256.onnx` entry at 256x256 and shows it consumes a source identity embedding. That confirms a real ONNX inference path exists in FaceFusion, but it does not establish that its weights are distributable or that the graph runs on ONNX Runtime Android / Mali.
- A third-party VisoMaster-Fusion implementation documents a fused ONNX file around 529 MiB and a separate embedding projection asset. This is useful for estimating storage and identifying the extra adapter required, but it is not an official Android export or proof of mobile operator compatibility.

References checked:
- Official source and MIT code licence: https://github.com/andrewyu90/Alphaface_Official
- Unresolved weight-permission question: https://github.com/andrewyu90/Alphaface_Official/issues/3
- FaceFusion model registry and 256x256 contract: https://github.com/facefusion/facefusion/blob/master/facefusion/processors/modules/face_swapper/core.py
- Third-party ONNX export notes (technical reference only): https://github.com/VisoMasterFusion/VisoMaster-Fusion

Decision: add AlphaFace to the **technical shortlist**, not the approved model list. Before implementation, obtain written weight-use permission or a clear model-specific licence, identify the matching ArcFace encoder and projection matrix terms, pin hashes, then run ONNX graph/operator inspection and a CPU Android smoke test. Do not download or bundle the demo checkpoint as an assumed MIT asset.

## Follow-up: GHOST / ai-forever model-chain audit (2026-12-01)

GHOST is a genuine image/video face-swap architecture and its upstream repository carries an Apache-2.0 source licence. FaceFusion also publishes three 256x256 ONNX GHOST swapper variants (ghost_1_256, ghost_2_256, ghost_3_256) and marks the swapper asset vendor as ai-forever / Apache-2.0. This makes GHOST a stronger technical candidate than the previously reviewed InsightFace-only pipelines.

However, the complete inference chain is not yet licence-clean:

- The upstream download_models.sh does not download only GHOST generator weights. It also fetches ArcFace backbone.pth, InsightFace glintr100.onnx, and scrfd_10g_bnkps.onnx, in addition to the GHOST generator/discriminator checkpoints and an eye-landmark model. The Apache-2.0 repository licence alone does not prove those third-party detector/recognition weights are Apache-2.0.
- FaceFusion's GHOST ONNX entries require a separate crossface_ghost.onnx embedding-converter model. FaceFusion's licence table labels CrossFace as OpenRAIL-M, while the GHOST swapper is Apache-2.0. The converter's restrictions must be reviewed independently.
- The FaceFusion GHOST configuration expects an ArcFace-112-v1 source embedding, a 256x256 target crop, and RGB normalization with mean/std 0.5. This is a paired model contract, not a direct image-to-image ONNX call. The exact compatible ArcFace encoder and converter input/output tensor contracts still need to be pinned and tested.
- FaceFusion's metadata establishes the ONNX asset and nominal model input size, but does not establish Android ONNX Runtime compatibility, NNAPI/Vulkan acceleration, or performance on Mali-G77. No Dimensity 1200 test has been found.

References:
- GHOST upstream repository and Apache-2.0 licence: https://github.com/ai-forever/ghost
- GHOST model download script showing separate ArcFace / InsightFace dependencies: https://github.com/ai-forever/ghost/blob/main/download_models.sh
- FaceFusion GHOST model registry and paired converter: https://github.com/facefusion/facefusion/blob/master/facefusion/processors/modules/face_swapper/core.py
- FaceFusion asset licence table (GHOST Apache-2.0; CrossFace OpenRAIL-M; ArcFace Non-Commercial): https://docs.facefusion.io/introduction/licenses

Decision:
1. Promote GHOST to the best current technical candidate for an isolated ONNX feasibility test, not to an approved distributable model bundle.
2. Do not assume the ArcFace detector/recognition assets or CrossFace converter inherit GHOST's Apache-2.0 licence.
3. First obtain a compatible, legally usable face detector and identity encoder, or written permission for the exact assets; then pin all ONNX hashes and inspect both swapper and converter graph inputs/outputs/operators.
4. Run a CPU-only Android test on one still image before considering GPU/Vulkan. The current app remains geometric OpenCV only; this audit does not add neural face swapping.
## Follow-up: GHOST's actual identity-embedding dependency (2026-12-01)

A closer read of the upstream inference code and FaceFusion's current recognizer resolves an important compatibility issue:

- The original ai-forever GHOST inference constructs an iresnet100 ArcFace network, loads arcface_model/backbone.pth, and feeds its 512-dimensional identity embedding into the GHOST generator. The upstream download script separately fetches this checkpoint; the repository Apache-2.0 licence does not by itself establish the checkpoint's licence.
- FaceFusion's ONNX GHOST registration instead declares the arcface_112_v1 template and attaches crossface_ghost.onnx as an embedding converter. FaceFusion's active ArcFace recognizer is a different asset, arcface_w600k_r50.onnx, explicitly tagged Non-Commercial in its model registry. The converter is therefore not an optional optimization; it is part of the model compatibility chain.
- The published GHOST swapper ONNX being Apache-2.0 does not make either the source ArcFace checkpoint, FaceFusion's ArcFace recognizer, or the CrossFace converter Apache-2.0. A 512-D tensor shape alone is insufficient evidence that two identity encoders are semantically interchangeable.

Implementation consequence: do not connect the app's existing face landmarks to GHOST by simply manufacturing a 512-element tensor or reusing an arbitrary embedding. The next viable route is either (a) obtain the exact original GHOST-compatible ArcFace checkpoint with explicit redistribution/use rights and export it reproducibly, or (b) obtain a written licence for the exact FaceFusion ArcFace + CrossFace pair. Then validate numerical embedding compatibility and the two ONNX graphs before coding the inference adapter.

Sources inspected:
- https://github.com/ai-forever/ghost/blob/main/inference.py
- https://github.com/ai-forever/ghost/blob/main/download_models.sh
- https://github.com/facefusion/facefusion/blob/master/facefusion/face_recognizer.py
- https://github.com/facefusion/facefusion/blob/master/facefusion/processors/modules/face_swapper/core.py
- https://docs.facefusion.io/introduction/licenses

## Follow-up: GHOST ArcFace checkpoint permission remains unanswered (2026-12-01)

The exact official GHOST release asset was identified rather than inferred from the repository README:

- Release tag: `arcface`
- Asset: `backbone.pth`, GitHub asset ID `51746784`, 261,223,796 bytes (about 249 MiB).
- Release description: "InsightFace arcface model"; the release does not attach a separate licence or identify the precise upstream checkpoint/version.
- GHOST maintainer Alexander Groshev answered issue #88 on 2024-01-15 that "the model license is Apache 2.0" and commercial use is permitted. However, the question was about "your model" and does not explicitly name the separately hosted ArcFace asset.
- A later comment on the same issue (2024-10-24) specifically questioned commercial use of ArcFace. A new comment on 2026-10-24 asks the maintainers to clarify permission for this exact `backbone.pth` asset, its upstream provenance, and whether even personal non-commercial use is allowed. No maintainer answer is present in the issue comments reviewed on 2026-12-01.

Therefore the prior general Apache-2.0 statement is not sufficient evidence to clear this separately hosted InsightFace checkpoint. Do not bundle or redistribute `backbone.pth`, and do not tell users that its personal-use or commercial-use rights are confirmed. This is a rights/provenance blocker, not an ONNX engineering blocker.

Useful primary records:
- Exact release and asset metadata: https://github.com/ai-forever/ghost/releases/tag/arcface
- Maintainer's general GHOST-model statement and subsequent ArcFace questions: https://github.com/ai-forever/ghost/issues/88
- Exact upstream download reference: https://github.com/ai-forever/ghost/blob/main/download_models.sh

Decision update:
1. Keep the GHOST generator ONNX as the leading technical candidate.
2. Keep the original ArcFace checkpoint in the blocked/uncleared category until the maintainer explicitly identifies its licence and upstream provenance.
3. Do not substitute FaceFusion's Non-Commercial ArcFace model for it without validating the CrossFace conversion pair and accepting that model's restrictions.
4. In parallel, search for a genuinely permissive, compatible identity encoder or a model that accepts source and target images directly, so the project is not stalled on this one checkpoint.


## Follow-up: direct image-conditioned swapper alternatives (2026-12-01)

A targeted scan for models that take source identity and target image/crop directly, avoiding the GHOST-specific ArcFace/CrossFace pairing, did not identify a currently suitable Android/Mali model with clearly permissive weights:

- **FaceDancer** is a genuine pose-/occlusion-aware identity-transfer model, but its model card explicitly applies CC BY-NC-SA 4.0 and says both the weights and generated outputs cannot be used commercially. Its published implementation is TensorFlow/HDF5-oriented and not an Android ONNX drop-in. It is not a clean replacement.
- **DreamID-V** has an Apache-2.0 repository, but its diffusion-transformer design is a video-oriented research pipeline, not a lightweight mobile still-image model. Repository source licensing does not establish checkpoint redistribution rights or Android/Mali feasibility.
- **MediaBox** is a useful ONNX integration reference, but its documented neural swap still downloads InsightFace ArcFace and INSwapper weights marked Non-Commercial. Its MIT application licence does not change those model terms.
- **FaceOff** and **Ravana** are desktop CUDA/ONNX applications whose documented default face-swap pipelines depend on InsightFace non-commercial models. They do not solve either the model-rights blocker or Android/Mali deployment.
- **Reswapper** is an Inswapper-style reproduction with AGPL-3.0 source and ArcFace-derived latent inputs; it is not evidence of a permissively licensed mobile-ready pretrained identity encoder/swapper pair.

References reviewed:
- FaceDancer model card and weight terms: https://huggingface.co/felixrosberg/FaceDancer
- DreamID-V repository: https://github.com/bytedance/DreamID-V
- MediaBox model and licence notes: https://github.com/akram0zaki/mediabox
- FaceOff model requirements and licence notes: https://github.com/thebiglaskowski/faceoff
- Ravana model licence notes: https://github.com/mrigankad/Ravana
- Reswapper technical profile: https://openvist.com/site/reswapper/

Decision:
1. Do not promote FaceDancer or DreamID-V as Android implementation candidates for this branch.
2. Keep GHOST as the best current technical candidate, but keep its ArcFace identity encoder and FaceFusion CrossFace route blocked until exact asset permissions and compatibility are established.
3. Stop spending cycles on wrappers around InsightFace Non-Commercial weights; a permissive wrapper does not make the weights permissive.
4. The next meaningful route is either a written licence for a complete, pinned model chain or an independently trained/commissioned identity encoder + swapper whose training data, weights, export and redistribution rights are documented. A newly trained model is a separate substantial effort, not a quick Android patch.


## Follow-up: inspect FaceFusion Mobile's actual non-Qualcomm implementation (2026-12-01)

The source tree was inspected at pinned commit `afe1467e4c50c05c401283caedd3795d9d2d88d1`, not only from its README/model card.

Technical findings:
- The Android project contains a real native ncnn backend in `work/android/app/src/main/cpp/ffnn_ncnn.cpp`, compiled conditionally through `FF_NCNN` in CMake. It maps YOLOFace detection, 2DFAN4 landmarks, ArcFace recognition and HyperSwap 1a/1b/1c model contracts.
- The ncnn path explicitly supports CPU/NEON and Vulkan GPU execution. It runs a GPU-vs-CPU detector agreement check and can fall back to CPU for the process when GPU output disagrees. It also exposes a low-memory mode by disabling Winograd.
- The native model contract for HyperSwap is a 512-float source identity embedding plus a 256x256 target face crop. This is a real identity-conditioned neural swapper, not geometric warping.
- Its model downloader uses a manifest with file sizes and SHA256 checks, and supports resumable downloads. The model set is not embedded in the APK.
- The project reports approximately 2 GB memory for the regular GPU+CPU model set and a lower-memory mode at a substantial speed cost. These figures are not measurements on Dimensity 1200 / Mali-G77.
- The README states Android 12 / ARM64 and GPU+CPU fallback for non-Qualcomm devices, but its published real-device performance/test statement is for Snapdragon 8 Elite. No verified Mali-G77 test was found in the inspected materials.

Source/licence findings:
- GitHub repository metadata reports no repository-level SPDX licence (`license: null`), and the inspected tree has no root LICENSE file. Its README describes it as a mobile port of FaceFusion and directs users to FaceFusion's OpenRAIL-AS terms.
- The separate model card confirms mixed terms: ArcFace and INSwapper Non-Commercial; HyperSwap 1a ResearchRAIL; YOLOFace GPL-3.0; 2DFAN4 MIT; NSFW checker Apache-2.0; optional components have their own terms.
- Therefore this is a strong technical reference and a possible separately installed test app, but not source that this project can safely copy into a redistributed APK without resolving applicable source and per-model terms.

Pinned source files inspected:
- https://github.com/AbrahamPaulJ/facefusion-mobile/tree/afe1467e4c50c05c401283caedd3795d9d2d88d1/work/android/app/src/main/cpp
- https://github.com/AbrahamPaulJ/facefusion-mobile/blob/afe1467e4c50c05c401283caedd3795d9d2d88d1/work/android/app/src/main/cpp/ffnn_ncnn.cpp
- https://github.com/AbrahamPaulJ/facefusion-mobile/blob/afe1467e4c50c05c401283caedd3795d9d2d88d1/work/android/app/src/main/cpp/CMakeLists.txt
- https://github.com/AbrahamPaulJ/facefusion-mobile/blob/afe1467e4c50c05c401283caedd3795d9d2d88d1/work/android/app/src/main/java/com/facefusion/mobile/ModelDownload.kt
- https://huggingface.co/AbrahamPJ/facefusion-mobile-models

Decision update:
1. Promote FaceFusion Mobile ncnn to the strongest technical reference for the non-Qualcomm Android path; it is more concrete than a standalone GHOST ONNX experiment because detector, recognizer, swapper, model download, Vulkan fallback and app integration are already implemented together.
2. Do not copy its code or redistribute its model bundle until source and every model licence are cleared.
3. The lowest-risk next validation is to install/test the upstream app separately on the target phone (if its current release is available and its terms are acceptable), recording whether ncnn CPU loads the model set and completes one still-image swap. Then test Vulkan and compare against CPU. This tests target hardware without destabilising this repository.
4. If the target test succeeds, decide whether to request a licence/permission for integration, build a clean-room adapter around independently licensed components, or keep the upstream app separate. Do not claim the existing tro-ly-ai app has acquired this capability from this audit.


### Upstream test APK availability

At audit time, the upstream GitHub latest release is `v0.9.41`, published 2026-10-21. Its release asset is `facefusion-mobile-0.9.41-release.apk` (71,498,136 bytes; SHA256 `86f7bac62e7ab095658d4f6289b400d7de195f48390c8d9bbebfb2f66f1cc0ae`). This provides a concrete separately installable test artifact. It is a separate app/package and does not replace or update tro-ly-ai. Installing it is optional and should be done only after reviewing FaceFusion OpenRAIL-AS and the model-specific restrictions; first-run model download is roughly 604 MB for the ncnn set.

Release page: https://github.com/AbrahamPaulJ/facefusion-mobile/releases/tag/v0.9.41


### Critical qualification: ncnn has not yet been validated on a real non-Qualcomm phone

The upstream model card explicitly narrows the evidence: its `ncnn/` set has only been run on a Snapdragon with the Qualcomm NPU disabled. That is not equivalent to a MediaTek phone with a Mali GPU. The upstream release README's performance figures are also from Snapdragon 8 Elite, and the upstream release v0.9.41 says its newer LivePortrait editor/animator models need Snapdragon and have no non-Qualcomm variant. Do not describe FaceFusion Mobile as confirmed Dimensity/Mali-compatible; describe it as an implemented generic ncnn/Vulkan path with unverified Mali model compatibility.

This changes the test gate. Before any integration work, test the actual upstream release on the target phone:
1. Install separately; confirm it launches and identifies the device as the ncnn/non-Qualcomm path.
2. Download the ncnn set (~604.1 MB) on Wi-Fi and confirm every model passes the app's SHA256 validation.
3. Force CPU first; load models and complete a still-image face swap. Record app version, Android build, free RAM, load time, processing time, and output.
4. Only if CPU works, test Vulkan/Automatic. Compare detection, output identity, artifacts, crashes and latency against CPU. If the GPU agreement check fails, retain CPU fallback.
5. Save the app's bug report and logs. A GPU speed claim requires a real Mali run; do not extrapolate Snapdragon timing.

The source project has a model low-memory mode (reported as reducing about 2.0 GB to about 1.1 GB on its test setup), but this is not a guarantee for the target device. Keep image-only acceptance separate from video acceptance; video adds sustained memory/thermal load and must be tested independently.



### Native ncnn backend code review: GPU self-test scope (2026-12-01)

A source-level review of the pinned upstream `ffnn_ncnn.cpp` and Android `CMakeLists.txt` adds an important qualification to the proposed Mali test:

- The ncnn backend does have a real CPU/Vulkan switch. It enables Vulkan compute only when the selected model placement requests GPU and the build has `NCNN_VULKAN`; it checks `ncnn::get_gpu_count()` at initialization.
- Automatic GPU trust is decided by running **YOLOFace detector only** on a deterministic synthetic frame, once on Vulkan and once on CPU. It compares output tensors and accepts the GPU at SNR >= 20 dB. If that detector test fails, Auto pins later model loads to CPU.
- This is a useful driver smoke/correctness gate, but it does **not** validate ArcFace embeddings, FAN2D landmarks, HyperSwap identity output, face compositing, or the final saved image on Mali. A detector pass must not be reported as proof that the complete face-swap pipeline is GPU-correct.
- The backend configures fp16 packed layout, fp16 storage and fp16 arithmetic for loaded ncnn models. These settings need real-device testing; a Mali driver can expose precision/operator issues not caught by the detector-only probe.
- Explicit CPU mode remains available. The upstream code comments also document CPU placement for some stages because GPU output was measurably wrong in their testing. Do not assume every stage should be forced to Vulkan.

Updated target-device acceptance gate:
1. CPU-only end-to-end still swap first; retain the output as the reference.
2. Auto/Vulkan end-to-end still swap; compare face detection, landmarks, source identity similarity, visual artifacts and saved image against CPU.
3. Test at least several different face poses/lighting conditions, not only the synthetic detector probe.
4. Repeat inference to check memory stability and thermal throttling.
5. If detector check passes but any later stage/output is wrong, force CPU for the affected stage or the whole pipeline; do not call the GPU path validated.

The CMake file builds the ncnn backend only when `FF_NCNN` is enabled and a staged static ncnn library exists. Merely building the current tro-ly-ai app or packaging Vulkan support does not mean this backend or its models are present in that APK.

Reviewed pinned files:
- https://github.com/AbrahamPaulJ/facefusion-mobile/blob/afe1467e4c50c05c401283caedd3795d9d2d88d1/work/android/app/src/main/cpp/ffnn_ncnn.cpp
- https://github.com/AbrahamPaulJ/facefusion-mobile/blob/afe1467e4c50c05c401283caedd3795d9d2d88d1/work/android/app/src/main/cpp/CMakeLists.txt


### Follow-up: latest upstream release and public device reports (2026-12-01)

The GitHub Releases API still identifies `v0.9.41` (2026-10-21) as the latest published FaceFusion Mobile release. Its APK asset is 71,498,136 bytes and GitHub reports SHA256 `86f7bac62e7ab095658d4f6289b400d7de195f48390c8d9bbebfb2f66f1cc0ae`. The release adds Snapdragon-only LivePortrait editor/animator features; it explicitly says those models are not offered on phones without a Qualcomm NPU. This does not improve the non-Qualcomm face-swap evidence.

A targeted scan of the upstream repository's public issues for `MediaTek`, `Mali`, and `non-Qualcomm Vulkan` found no matching issue reports. Absence of issue reports is not evidence of compatibility or incompatibility; it means there is still no public, reproducible Dimensity/Mali end-to-end test to rely on.

The upstream model card continues to say the ncnn set has only been run on a Snapdragon with the NPU disabled. Therefore the next useful evidence must come from the actual Redmi K40 Gaming: a successful CPU-only still-image swap, then a separate Vulkan comparison. Until then, avoid building the 604 MB model bundle into this app or promising an APK that works on Mali.

Sources:
- https://github.com/AbrahamPaulJ/facefusion-mobile/releases/tag/v0.9.41
- https://huggingface.co/sutv/facefusion-mobile-models
- https://github.com/AbrahamPaulJ/facefusion-mobile/issues


### Mali Vulkan precision-risk review: real ncnn reports (2026-12-01)

A further check of Tencent/ncnn issue reports found concrete examples of silent wrong inference on Mali Vulkan. These do not prove the Dimensity 1200 / Mali-G77 will fail, because the reported devices use other Mali generations and driver versions, but they make a simple “Vulkan device found + no crash” test inadequate.

- ncnn issue #6818 reports inaccurate YOLOv8 boxes on MediaTek MT6899 / Mali-G720 MC8 (Android 16): Vulkan initialized and inference completed without crashing, but detections were shifted/missed; CPU gave correct results. The report was still open when reviewed.
- ncnn issue #7054 reports wrong NanoDet detections on Mali-G715 with newer driver 54.1/54.3 using default fp16. On the reported Pixel 8, fp32 corrected the results; fp16 storage with fp32 arithmetic also corrected one driver version. Another Adreno case remained intermittent even with fp32. The report was open and did not establish a universal workaround.
- ncnn's own Vulkan FAQ warns that some drivers can produce wrong results and that GPU inference on ARM phones can be slower than CPU.

Important interaction with FaceFusion Mobile: its pinned ncnn backend explicitly enables `use_fp16_packed`, `use_fp16_storage`, and `use_fp16_arithmetic` for every model. Its Auto GPU self-test compares YOLOFace CPU/GPU output on one synthetic smooth frame; a pass does not rule out real-photo precision errors in detector outputs or errors in FAN2D, ArcFace and HyperSwap.

Revised Mali test matrix before considering GPU acceleration:
1. CPU-only end-to-end output is the correctness reference.
2. Vulkan with upstream defaults (fp16 packed/storage/arithmetic): compare real-photo detector boxes, landmarks, embedding similarity and final swap output against CPU.
3. If wrong, rebuild/test a diagnostic fp32 Vulkan variant with all three fp16 options disabled; separately test fp16 storage with fp32 arithmetic only if the build exposes that configuration.
4. Do not treat a detector synthetic-frame pass as sufficient; test several real images and repeat runs.
5. Keep CPU as the accepted fallback unless the full face-swap result is correct. GPU speed is a separate acceptance criterion from correctness.

This is a test-plan update, not a claim that a new build or target-device test has been completed.

References:
- https://github.com/Tencent/ncnn/issues/6818
- https://github.com/Tencent/ncnn/issues/7054
- https://ncnn.readthedocs.io/en/latest/how-to-use-and-FAQ/FAQ-ncnn-vulkan.html


### Important correction: llama.cpp Vulkan is the app's current GPU backend

The app's current native build compiles **ggml/llama.cpp Vulkan** (`GGML_VULKAN=ON`), not ncnn. The ncnn Mali precision reports above are useful evidence that Vulkan success does not guarantee numerical correctness, but they are not direct evidence about ggml or this app's face-swap engine. FaceFusion Mobile's ncnn backend is a separate candidate and has not been integrated into this repository.

A more directly relevant ggml report was found: llama.cpp issue #30920 describes a MediaTek Dimensity 9000 / Mali-G710 / Android 16 device where the GPU enumerates, but model loading and then queue submission crash. The issue author says the buffer-device-address and dispatcher fixes address the first crash, while a separate QueueSubmit crash remains. This is not the target Dimensity 1200 / Mali-G77, but it is the same ggml Vulkan backend family and demonstrates that GPU enumeration/build success is not runtime validation.

The repository's `patch-mali-vulkan.cmake` applies compatibility edits for extension enablement, dispatcher initialization, internally synchronized queues, and queue getter fallback. These edits must not be described as a proven fix for the later QueueSubmit failure; the target device still needs an actual model load and repeated inference test. The Android workflow's current Vulkan check only verifies that shared libraries are present in the APK.

Also corrected the CMake comment: `GGML_VULKAN=ON` means Vulkan is compiled in now; it is experimental, not disabled. CPU remains the required fallback until physical-device tests pass.

Reference:
- https://github.com/ggml-org/llama.cpp/issues/30920


### Direct target-class evidence: Mali-G77 MC9 / Dimensity 1200-AI

A maintainer comment on ggml-org/llama.cpp issue #30920 (2026-10-27) reports successful end-to-end Vulkan inference on **Mali-G77 MC9, MediaTek MT6893 / Dimensity 1200-AI, Android 13** after applying the same five compatibility fixes used by this repository: extension guards/enabling, dispatcher reinitialization, disabling ARM internally synchronized queues, and falling back from `getQueue2()` to `getQueue()` when the returned queue is null. The report includes successful Qwen2 1B Q4_K_M benchmarks with Vulkan and CPU.

This is substantially stronger evidence for the target GPU family than the earlier Mali-G710/G720 reports. The target Redmi K40 Gaming uses Dimensity 1200 / Mali-G77, while the reported phone is Dimensity 1200-AI / Mali-G77 MC9; this is close architectural evidence, **not proof for the exact handset, firmware, Android build, or current pinned llama.cpp revision**.

Consequently, retain the current compatibility patch and proceed to a physical-device test rather than abandoning Vulkan. Required validation on the actual phone remains: app startup, model load, a short prompt, repeated inference, background/foreground behavior, and CPU comparison. Also test with Vulkan genuinely disabled for a clean CPU-only fallback; do not assume setting GPU layers to zero is sufficient in every Vulkan-enabled build.

Reference:
- https://github.com/ggml-org/llama.cpp/issues/30920 (PeterGara comment dated 2026-10-27)
- https://github.com/PeterGara/llama-android-vulkan-build


## Mali-G77 ggml patch applicability check (2026-12-01)

The five textual patch anchors in `app/src/main/cpp/patch-mali-vulkan.cmake` were checked against the exact llama.cpp source pinned by the Android build (`918fe468dbaae80bcdaf975c1b368023f2578ead`, file `ggml/src/ggml-vulkan/ggml-vulkan.cpp`). All five anchors are present exactly once in that pinned file:

1. Vulkan 1.2 memory-model feature assignment.
2. `VK_KHR_16bit_storage` extension push.
3. Logical-device creation.
4. Internally synchronized queue feature assignment.
5. `getQueue2(queue_info2)` queue retrieval.

This confirms that the CMake patch's search/replace anchors match the pinned upstream revision; it does **not** prove that the patched backend runs correctly on the Redmi K40 Gaming. GitHub Actions run [46639782284](https://github.com/kcmarik555-maker/tro-ly-ai/actions/runs/46639782284) is still compiling the Android native engine at the time of this check; APK packaging and physical-device inference remain unverified.



## FaceFusion Mobile integration feasibility review (2026-12-01)

A source-level review of upstream `AbrahamPaulJ/facefusion-mobile` confirms that it is a real neural face-swap implementation, not just a UI demo. Its non-Qualcomm route uses ncnn (NEON CPU and optional Vulkan) and has explicit model IO contracts for YOLOFace, 2DFAN4, ArcFace and HyperSwap. In particular, HyperSwap takes a 512-element source identity embedding first and a 256x256 target image second; reversing these inputs produces numerically valid but meaningless output. The upstream code also performs a CPU-vs-GPU detector agreement check before trusting ncnn Vulkan.

However, it is **not a safe drop-in dependency** for tro-ly-ai:

1. Its native pipeline and JNI surface are a large implementation, not a single ONNX model adapter. Reusing it requires porting the pipeline, preprocessing/postprocessing, model manager, JNI calls, image/video flow and ncnn build/staging as a coherent unit.
2. The upstream Android build notes require NDK 27.2.12479018, CMake 3.22.1 and a staged ncnn static build for the non-Qualcomm path. The current tro-ly-ai build does not stage or link this ncnn library; its existing Vulkan library is ggml/llama.cpp only.
3. The upstream project states that its FaceFusion base is OpenRAIL-AS, YOLOFace is GPL-3.0, ArcFace is Non-Commercial, and HyperSwap 1a is ResearchRAIL. These restrictions require a deliberate compatibility and distribution review before copying code or bundling weights into tro-ly-ai. Do not download, redistribute or package the weights as if they were permissively licensed.
4. The upstream project itself reports that the ncnn non-Qualcomm path was tested on a Snapdragon with the Qualcomm NPU disabled; it does not establish successful end-to-end results on Mali-G77 / Dimensity 1200. Its synthetic detector GPU-vs-CPU check is useful but insufficient to certify all model stages on this Mali driver.

Implementation decision:
- Do not copy the upstream application wholesale or bundle its current model set into tro-ly-ai.
- Keep the current geometric OpenCV path clearly labelled as a fallback/prototype; do not call it AI identity transfer.
- Continue evaluating a model + weights combination with redistribution terms compatible with the intended app distribution. A model is not accepted until its detector, landmarks, identity encoder, swapper, blending, and model-weight licences are all accounted for.
- Once a candidate is legally usable, first integrate a still-image CPU reference path and validate it on real photos. Only then add ncnn Vulkan as an optional acceleration path, with fp32-vs-fp16 real-image comparisons and CPU fallback. Video must reuse the validated per-frame swapper rather than merely decode and re-encode frames.

Reviewed upstream files:
- https://github.com/AbrahamPaulJ/facefusion-mobile/blob/afe1467e4c50c05c401283caedd3795d9d2d88d1/README.md
- https://github.com/AbrahamPaulJ/facefusion-mobile/blob/afe1467e4c50c05c401283caedd3795d9d2d88d1/work/android/BUILDING.md
- https://github.com/AbrahamPaulJ/facefusion-mobile/blob/afe1467e4c50c05c401283caedd3795d9d2d88d1/work/android/app/src/main/cpp/ffnn_ncnn.cpp
- https://github.com/AbrahamPaulJ/facefusion-mobile/blob/afe1467e4c50c05c401283caedd3795d9d2d88d1/work/android/app/src/main/cpp/CMakeLists.txt

This review is a source and licensing feasibility check. No neural engine has been integrated and no new APK has been built from this review.


## Alternative Android implementations checked (2026-12-01)

A further scan found Android projects that use ONNX Runtime with SCRFD/ArcFace/INSwapper, but they do not remove the model licensing blocker:
- `Parasaran-Python/android-face-fusion` declares its application source MIT, while explicitly stating its downloaded SCRFD, ArcFace and INSwapper models are InsightFace non-commercial research weights. Source-code MIT does not grant commercial or unrestricted rights to those weights.
- `modtry11/Offline-face-swap` describes a full still/video pipeline and ONNX Runtime Mobile, but its public README does not provide enough model-weight provenance/licence detail to approve redistributing or recommending its bundled model set. It also notes its buffalo_l output parsing is model-variant-specific and still needs real production model files.
- `JonS95/faceswap` is an Android MIT project, but its own README says its current path is geometric alignment/blending and that a learned swap model remains on the roadmap. It is not a neural identity-transfer solution today.

Decision: do not treat any of these as a clean, licence-cleared model bundle. The next candidate must provide explicit weight licences or require users to supply legally obtained weights themselves, and must have a reproducible CPU inference path before Mali Vulkan work begins.

References:
- https://github.com/Parasaran-Python/android-face-fusion
- https://github.com/modtry11/Offline-face-swap
- https://github.com/JonS95/faceswap


## MediaTek integration inventory check (2026-12-01)

A fresh recursive tree inspection of `kcmarik555-maker/tro-ly-ai` on `feature/face-swap-dimensity1200` confirms that the repository does **not** currently contain the actual ncnn backend implementation or its staging/build helper. In particular, the tree has no `ffnn_ncnn.cpp`, no ncnn headers/static archives, and no `stage_ncnn.sh`. The only ncnn-related native integration artifact currently present is the incomplete dispatcher draft under `patches/facefusion-mobile/0002-mediatek-ncnn-dispatcher-draft.patch`; the reviewed reference CMake file explicitly expects `ffnn_ncnn.cpp` and a staged `work/android/ncnn/lib/libncnn.a`.

Consequences:
- The reference dispatcher/JNI edits alone cannot produce a working MediaTek ncnn backend.
- Enabling `FF_MEDIATEK_ONLY` without the ncnn implementation and staged static dependencies must fail configuration or link, rather than being described as a working CPU fallback.
- The immediate engineering prerequisite is to port the pinned upstream `ffnn_ncnn.cpp` and the reproducible ncnn Android build/staging script, then compile a CPU-only ARM64 build first. Vulkan should remain opt-in until real-photo CPU/GPU output and stability are checked on the target Mali device.
- This repository inventory check does not change application source code and does not constitute a build or runtime test.

The current JNI reference's MediaTek `probeDeviceInfo()` path was also rechecked: it now tests `DeviceInfo.ok` and returns `ok=0` on failure. The earlier concern about a hard-coded success flag is therefore resolved in the current reference file and should not be treated as an outstanding defect.


## ncnn artifact staging helper added (2026-12-01)

Added `tools/stage_ncnn_android.sh` (commits `81c9668` and path correction `b4bb2e5`). It copies an already-built ncnn Android static archive, optional Vulkan/glslang archives, source headers and generated headers into the repository-root `ncnn/` directory expected by the reviewed Gradle/CMake configuration. It validates key inputs and writes `ncnn/STAGED.txt` with build provenance/configuration.

Important limits:
- This helper does not compile ncnn and does not create the missing `ffnn_ncnn.cpp` backend implementation.
- The staging script has not been executed in this environment; no ncnn build artifacts have been produced or checked.
- Before using the staged directory, verify its cache records `ANDROID_ABI=arm64-v8a` and the intended Vulkan/CPU options. Do not commit the generated static archives to Git.

Next blocker remains the actual ncnn backend source and a reproducible ARM64 ncnn build, followed by native compile/link validation.


## ncnn backend port boundary and stricter source guard (2026-12-01)

The pinned upstream ffnn_ncnn.cpp was inspected directly. It is coupled to FaceFusion Mobile's ffnn.h seam and its logical model-name mapping (yoloface, fan2d, arcface, hyperswap, etc.), pnnx blob naming/order, and a directory of converted .ncnn.param/.ncnn.bin model pairs. It is not a drop-in backend for this app's existing OnnxModelSession or FaceSwapImageProcessor.

The upstream backend also enables ncnn fp16 packed/storage/arithmetic options in its common model loader. This must not be assumed numerically safe on Mali-G77; a CPU-first port and per-model output checks are required before enabling Vulkan.

The repository's tools/check_face_swap_mediatek_source.py was tightened to require the backend implementation (ffnn_ncnn.cpp), seam header (ffnn.h), and staging helper in addition to CMake/dispatcher/JNI. Regression tests now include missing-backend and missing-stager cases. This is a fail-closed structural check, not a compiler or linker.

Port decision:
- Do not copy only ffnn_ncnn.cpp into the current app.
- Either port the complete FaceFusion Mobile pipeline/seam/model manager as a separately licensed subsystem, or implement a model-specific ONNX pipeline directly against the app's current ONNX Runtime layer.
- Before shipping, resolve the individual model-weight licenses; the upstream README states that models are not bundled because their licenses are not owned by that project.
- No backend source was integrated and no APK was built in this step.

# Personal Face Swap model decision — 2026-12-02

## User scope

The user selected personal use only, with no commercial use. The target device is Redmi K40 Gaming / MediaTek Dimensity 1200 / Mali-G77. The first deliverable remains a still-image swap running locally; video follows only after image inference is correct.

## Primary technical candidate: FaceFusion GHOST 2 256

Use `ghost_2_256` as the first swapper candidate, not INSwapper 128.

Upstream FaceFusion's model registry records:
- `ghost_2_256.onnx`: vendor AI-Forever, Apache-2.0, 256×256, RGB input normalized with mean 0.5 / std 0.5, template `arcface_112_v1`.
- Companion `crossface_ghost.onnx`: embedding converter, input node `input`; it is required by the Ghost swapper.
- Ghost's source identity path starts with a 512-dimensional face-recognition embedding, runs the CrossFace converter, and supplies the converted embedding as the swapper's `source` input. The aligned target crop is supplied as `target`.
- FaceFusion's current pipeline performs 5-point target alignment, normalizes the target crop, runs the swapper, denormalizes the output, and inverse-warps / blends it into the target frame.

Official FaceFusion assets release metadata gives these sizes:
- `ghost_2_256.onnx`: 738,727,769 bytes (~705 MiB).
- `crossface_ghost.onnx`: 22,083,800 bytes (~21 MiB).
- `arcface_w600k_r50.onnx`: 174,388,474 bytes (~166 MiB).
The three required model files total about 935 MB decimal (~892 MiB), excluding temporary download space and app cache.

SCRFD is not included in the required set for the first prototype: the app already has a MediaPipe Face Landmarker. It may provide face detection and mesh landmarks, but its five-point alignment must be mapped and tested against FaceFusion's `arcface_112_v1` template. Only add a separate detector if that test fails.

## Complete pipeline license gate

The GHOST 2 swapper itself is listed as Apache-2.0. That does not make the complete pipeline Apache-2.0:
- The CrossFace converter is listed as OpenRAIL-M in FaceFusion's model license inventory.
- The ArcFace model from InsightFace is listed as Non-Commercial. InsightFace's upstream notice describes pretrained models as available for non-commercial research purposes and, since 2025-11-24, asks users to contact InsightFace for licensing of recognition models and INSwapper models.
- A personal, non-commercial purpose is not automatically the same as non-commercial research. Do not assume this user scope is sufficient for every dependency.

Decision:
1. GHOST 2 is the preferred technical prototype swapper because its own weight license is Apache-2.0.
2. Keep the complete model set in a pending-rights state. Do not automatically download, mirror, bundle, or distribute any weights yet.
3. Before activating downloads, obtain/confirm terms for the exact CrossFace and ArcFace assets that cover the user's personal use. If those terms do not cover personal creative use, select a compatible identity encoder/converter pair with documented rights or obtain permission.
4. Reuse the app-managed MediaPipe Face Landmarker where possible, after validating its five-point alignment against `arcface_112_v1`.
5. No model file is copied into the APK or repository. The model store must be app-private, resumable, hash-pinned, and show each component's license and verification state.

## Device plan

- CPU-only ONNX Runtime first, intra-op threads 1, 2, then 4.
- Do not assume Mali Vulkan or NNAPI supports every operator in Ghost / CrossFace / ArcFace.
- Load one session at a time if memory requires it; reuse sessions for subsequent swaps.
- Require measured inference latency, peak memory, thermals, and repeat-run stability on the actual Dimensity 1200 device before enabling an accelerator.
- A successful Gradle build or ONNX graph load is not proof of a correct identity swap.

## Acceptance criteria for the first AI image prototype

1. Verify each downloaded or user-provided file against upstream-published SHA-256 and exact byte size. Hashes must be obtained from the pinned official release assets; do not invent them.
2. Inspect exact ONNX node names, element types, ranks, dimensions, layout and opset for all three required models.
3. Verify ArcFace alignment and preprocessing against a fixed fixture.
4. Verify CrossFace input/output contract and Ghost source/target input contract.
5. Hold target fixed while changing source identity; output identity must follow the source while target pose, expression, lighting and background remain target-derived.
6. Reject missing, mismatched, corrupted or unlicensed model components with explicit errors. Never label the existing triangle-warp output as AI.
7. Only after image tests pass, reuse the same loaded engine for a short video test.

## Upstream references

- FaceFusion model registry and Ghost execution path: https://github.com/facefusion/facefusion/blob/master/facefusion/processors/modules/face_swapper/core.py
- FaceFusion per-model license inventory: https://docs.facefusion.io/introduction/licenses
- FaceFusion assets releases: https://github.com/facefusion/facefusion-assets/releases
- InsightFace model license notice: https://github.com/deepinsight/insightface#license

This is a model selection and deployment gate. It does not claim that the Ghost pipeline has been integrated, that weights have been downloaded, or that inference has been tested on the target phone.


## User clarified intended use (2026-12-02)

The user selected option A: private personal entertainment / creative use, not non-commercial research.

This distinction matters. Do not treat "not commercial" as automatic permission under a model term limited to "non-commercial research purposes". Keep the InsightFace ArcFace checkpoint out of this user's personal-creative pipeline unless the rights holder confirms that this use is covered.

## Alternative investigated: GHOSTv2

Investigated `dimitribarbot/ghostv2` as a possible replacement route:
- Its repository states BSD-3-Clause for its source and pretrained GhostV2 generator/discriminator checkpoints.
- The inference download script also fetches a CVLFace AdaFace ViT embedding checkpoint, CVLFace DFA MobileNet, RetinaFace, FaceAlignment, GFPGAN and BiSeNet assets. These companion assets have their own provenance and terms; the repository's top-level BSD-3-Clause notice alone is not enough to clear every file.
- The published implementation is PyTorch / Lightning and the repository explicitly lists creating an ONNX export as future work. It is not a drop-in Android ONNX model.
- The default generator uses a 512-dimensional identity embedding and the model was trained using CVL ViT AdaFace. Substituting MediaPipe landmarks or a different embedding model without compatibility tests would not be valid.

Status: promising research lead, **not approved for app integration yet**. Before selecting it, verify the exact license and redistribution/use terms for every released checkpoint and dependency, inspect the model architecture and exportability, produce a reproducible ONNX export, and validate output parity against upstream PyTorch fixtures. Do not download or bundle its weights until that audit is complete.

## Current implementation truth

The Android `FaceSwapImageProcessor` remains a MediaPipe landmark + OpenCV triangle warp / seamless composite. It is explicitly geometric transfer, not neural identity synthesis. `OnnxModelSession` is generic runtime infrastructure only; it does not currently contain a GHOST/GHOSTv2 adapter or perform face swapping.


## GHOSTv2 technical audit (2026-12-02)

Primary source reviewed: `dimitribarbot/ghostv2` README, `Ghost/AEI_Net.py`, `utils/image_processing.py`, `utils/inference/inference_arguments.py`, and `download_inference_models.sh`.

### Findings

1. The upstream README explicitly says the GhostV2 pretrained generator/discriminator and repository code are BSD-3-Clause. This is a useful improvement over the InsightFace route for the swapper checkpoint itself. The same README lists CVLFace/AdaFace and other third-party model families separately; the repository-wide BSD notice must not be treated as a blanket license grant for those independent upstream weights.
2. The default trained pipeline uses CVL ViT face embeddings. Its generator is conditioned on a 512-dimensional identity vector. The source image is aligned/cropped to 256x256, normalized to [-1,1], encoded to a 512D embedding, and the target crop is fed to the generator. Replacing the CVL ViT embedding with MediaPipe landmarks, a different recognizer, or an arbitrary 512D vector is not compatible.
3. The model implementation is PyTorch. The upstream README explicitly lists creating an ONNX version of the pretrained model as a future improvement; there is no upstream Android ONNX export to consume directly.
4. The model graph is structurally exportable in principle: `AEI_Net.forward(Xt, z_id)` returns the generated image plus intermediate attributes. A controlled export wrapper should expose only the generated image, with fixed batch-one inputs `Xt=[1,3,256,256]` and `z_id=[1,512]`, and then compare ONNX Runtime output numerically against the upstream PyTorch output. These dimensions are inferred from the inspected architecture and default inference path, not yet verified from an exported ONNX file.
5. The current app's MediaPipe Face Landmarker provides a dense mesh, but its derived five-point landmarks have not been shown equivalent to the model's training-time `insightface_v2` alignment. Alignment parity must be measured before identity inference is trusted.
6. Upstream default post-processing uses separate face-alignment / restoration assets. The first Android prototype can avoid GFPGAN and use the app's existing inverse-warp/compositing path, but only after validating the GHOSTv2 generator itself. This may reduce model count and runtime memory; it may also reduce blending quality.

### Decision after audit

- **Keep GHOSTv2 as the leading candidate, but do not mark the complete stack rights-cleared yet.** The generator checkpoint is stated as BSD-3-Clause by its publisher; the exact CVL ViT AdaFace weight and training-data terms still need independent verification for personal creative use.
- Do not use the optional InsightFace ArcFace mode.
- Next engineering experiment, before Android integration: create a reproducible desktop export wrapper for the GhostV2 generator only; obtain the exact upstream generator and CVL embedding checkpoints from their official sources; record file sizes and SHA-256; inspect checkpoint metadata and all third-party notices; export the generator to ONNX; run fixed-fixture parity tests in ONNX Runtime CPU.
- If CVL embedding weight terms cannot be verified for personal creative use, stop this route rather than silently swapping in a different encoder. A compatible encoder requires retraining or a validated embedding-space conversion, not just matching the vector length.
- Only after export parity and rights checks pass should the Android Kotlin adapter be written. It must check exact ONNX names/types/shapes at runtime and use the existing reusable `OnnxModelSession`; do not change the image UI to claim AI until the source-identity test passes.


## CVLFace checkpoint / training-data license audit (2026-12-02)

Reviewed the CVLFace pretrained-model table and the Hugging Face model card for the ViT AdaFace family:
- The CVLFace model table identifies the available ViT AdaFace checkpoints by training set (including WebFace4M and WebFace12M).
- The model card does **not** grant a standalone permissive license for the pretrained weights; it tells users to follow the license of the training dataset.
- The GHOSTv2 README identifies CVL ViT AdaFace as its default identity encoder, but does not pin a specific Hugging Face repository revision or provide a separate license grant for the exact checkpoint used in its published generator.
- Therefore, the CVLFace source-code MIT license cannot be treated as permission for the weights. A code license and a checkpoint/data license are separate.
- The available WebFace documentation describes research-oriented dataset access/terms, but the exact applicable agreement for the particular CVLFace checkpoint used by GHOSTv2 has not been established here. Do not infer that personal creative use is covered simply because it is non-commercial.

Decision update:
1. The GHOSTv2 generator itself remains a promising BSD-3-Clause component, but its default identity-encoder checkpoint is still a blocking rights question.
2. Do not download, bundle, or ship the default CVL ViT weights until the exact checkpoint/revision and its governing dataset agreement are identified and confirmed to cover private personal creative use.
3. Do not switch to the WebFace4M ViT checkpoint merely because it is listed in CVLFace: the GHOSTv2 generator was trained with a particular embedding space, and an alternate checkpoint must first be shown to be the same compatible model/version and pass identity-output tests.
4. This audit does not establish a legally cleared GHOSTv2 end-to-end stack. The next useful engineering work is to identify and pin the exact upstream CVL ViT artifact and ask its publisher for the applicable weight/data terms; only then decide whether to proceed or choose/retrain a different encoder.

Sources reviewed:
- CVLFace pretrained model table: https://github.com/mk-minchul/CVLface/blob/main/cvlface/pretrained_models/README.md
- CVLFace WebFace4M ViT model card: https://huggingface.co/minchul/cvlface_adaface_vit_base_kprpe_webface4m
- GHOSTv2 upstream README: https://github.com/dimitribarbot/ghostv2
- WebFace dataset license/access context: https://face-benchmark.org/download.html


## Exact GHOSTv2 inference checkpoint pinned (2026-12-02)

A direct inspection of the upstream `download_inference_models.sh`, `utils/inference/inference_arguments.py`, and GitHub release API for tag `v1.0.0` resolves the previously unknown default encoder artifact:

- Exact file: `cvlface_adaface_vit_base_webface4m.safetensors`
- Upstream release: `dimitribarbot/ghostv2`, tag `v1.0.0`
- Published byte size: `459516232`
- Asset ID: `225435463`
- Official download: `https://github.com/dimitribarbot/ghostv2/releases/download/v1.0.0/cvlface_adaface_vit_base_webface4m.safetensors`
- The same inference script also downloads `cvlface_DFA_mobilenet.safetensors` (2,007,980 bytes in that release), which is the CVLFace aligner configured by default.
- The GHOSTv2 inference arguments set `face_embeddings="cvl_vit"` by default. The model card for `minchul/cvlface_adaface_vit_base_kprpe_webface4m` says to cite the paper and follow the training dataset license; it does not provide a standalone weight license.
- The release API reports no digest for the weight asset. Do not invent a SHA-256. A local SHA-256 can be recorded after a lawful download, but it is not an upstream-published verification hash.

This resolves the *identity of the artifact*, not its legal clearance. The checkpoint is specifically WebFace4M-based, so the applicable WebFace4M dataset agreement must be checked. The repo's BSD-3-Clause license and CVLFace code license do not override the training-data terms. Until that agreement is confirmed to cover personal creative use, keep this checkpoint blocked and do not download or bundle it.

Additional exact references:
- GHOSTv2 inference downloader: https://github.com/dimitribarbot/ghostv2/blob/main/download_inference_models.sh
- GHOSTv2 inference defaults: https://github.com/dimitribarbot/ghostv2/blob/main/utils/inference/inference_arguments.py
- GHOSTv2 v1.0.0 release: https://github.com/dimitribarbot/ghostv2/releases/tag/v1.0.0
- CVLFace WebFace4M ViT model card: https://huggingface.co/minchul/cvlface_adaface_vit_base_kprpe_webface4m


## WebFace4M terms: stronger evidence and corrected source distinction (2026-12-02)

Follow-up review of the official CVLFace training-data instructions and the AdaFace maintainer's response materially strengthens the rights warning:

- CVLFace's own `docs/pages/train_datasets.md` identifies WebFace4M as the `0` split of WebFace260M and instructs researchers to obtain a download link/password from the dataset project, then unpack that split as WebFace4M.
- A separate current third-party dataset reference describes WebFace4M access as research use under a signed agreement. The present face-benchmark.org page states it is no longer controlled by the original authors and directs users to the authors' paper/contact route. Do not rely on that current page as the license itself; obtain the actual agreement from the dataset authors.
- AdaFace maintainer Minchul Kim responded to a 2026 request asking whether a WebFace4M pretrained checkpoint could be deployed in a commercial mobile app: he directed the requester to Michigan State University's Innovation Center for commercial-use questions. This is not a blanket permission or a definitive ruling on private personal use, but it confirms that the repository MIT license alone should not be treated as clearance for the pretrained weights.
- The GHOSTv2 release file `cvlface_adaface_vit_base_webface4m.safetensors` is the WebFace4M-based default identity encoder. The previous note's reference to the WebFace260M page is contextual only; the operative dataset split is WebFace4M, distributed within the WebFace260M collection.

Decision:
1. Keep the GHOSTv2 + default CVLFace WebFace4M identity pipeline blocked for model redistribution/bundling until the original dataset authors / relevant rights office confirm the applicable agreement.
2. For the user's private personal creative use, do not claim the use is permitted or prohibited based on the public material alone; the model card defers to dataset terms, and those terms must be obtained/read.
3. A non-WebFace4M encoder cannot simply be swapped into the pretrained GHOSTv2 generator. Any alternative requires a compatible embedding-space mapping, generator retraining/fine-tuning under clear data rights, and measured image-quality/identity tests.
4. A potential clean path is a model trained from consented/licensed face images with explicit redistribution and personal-use rights, or an encoder whose weight license and training-data rights explicitly allow the intended use. This is a future model-selection/retraining task, not an immediate drop-in replacement.

Sources:
- CVLFace WebFace4M dataset instructions: https://github.com/mk-minchul/CVLface/blob/main/docs/pages/train_datasets.md
- AdaFace maintainer response, issue #175: https://github.com/mk-minchul/AdaFace/issues/175
- WebFace4M model card: https://huggingface.co/minchul/cvlface_adaface_vit_base_kprpe_webface4m
- WebFace dataset current status/provenance: https://face-benchmark.org/download.html


## Alternative mobile face-swap implementations audit (2026-12-02)

Two practical alternatives were checked to avoid treating a detector/recognizer checkpoint as a drop-in GHOSTv2 replacement.

### Seanseattle/MobileFaceSwap (AAAI 2022)
- The repository source is Apache-2.0 and implements a lightweight face-swap generator aimed at video.
- Its README requires `insightface==0.2.1` and distributes pretrained model files via Baidu Drive / Google Drive without a separate explicit weight license in the README.
- Its source includes `models/arcface.py`; therefore the pipeline has an ArcFace/InsightFace identity dependency. The current InsightFace project states its pretrained models are for non-commercial research and requests separate licensing for swap/recognition weights.
- Result: interesting architecture for research, but not a rights-cleared plug-in for this personal-use Android app. Apache-2.0 on repository code does not resolve the external model assets or InsightFace checkpoint terms. No model download or integration performed.

### FaceFusion Mobile (AbrahamPaulJ)
- This is a real Kotlin Android implementation of offline face swapping and provides both Qualcomm Hexagon and generic ncnn/Vulkan+CPU paths. Its README reports Android 12+ / arm64 and documents GPU+CPU fallback for non-Qualcomm phones.
- The model set is mixed-license: the published list identifies `arcface_w600k_r50` and `inswapper_128` as Non-Commercial, `hyperswap_1a_256` as ResearchRAIL, and other components under their respective licenses. The app is based on FaceFusion OpenRAIL-AS, which also has use restrictions.
- This demonstrates a viable *engineering reference* for Android GPU/CPU inference, but its default weights are not a clean permissive replacement. No copying of its code or model assets into this project is authorized by this audit.
- The Redmi K40 Gaming's Mali-G77 is not a Qualcomm Hexagon NPU; if this route is ever prototyped, it would use the generic Vulkan/CPU path, and performance/compatibility must be measured on the actual device. Do not quote the Snapdragon benchmark as a Dimensity result.

Decision:
1. Do not switch to MobileFaceSwap merely because its repository is Apache-2.0; the external pretrained assets and InsightFace dependency remain unresolved.
2. Treat FaceFusion Mobile as a reference for ncnn/Vulkan Android integration only, not as a license-cleared model source.
3. Continue prioritizing an end-to-end pipeline with explicit rights for both generator and identity encoder, and test on Redmi K40 Gaming before promising speed.
4. Keep the current landmark/OpenCV mode honestly labeled as geometric compositing until a neural generator is integrated and passes real image fixtures.
 
Sources reviewed:
- MobileFaceSwap repository and README: https://github.com/Seanseattle/MobileFaceSwap
- MobileFaceSwap model architecture: https://github.com/Seanseattle/MobileFaceSwap/tree/master/models
- InsightFace current model licensing statement: https://github.com/deepinsight/insightface
- FaceFusion Mobile Android implementation: https://github.com/AbrahamPaulJ/facefusion-mobile
- FaceFusion Mobile model license table: https://huggingface.co/AbrahamPJ/facefusion-mobile-models


## AuraFace-v1 ONNX identity encoder audit (2026-12-02)

A primary-source review of the publisher's Hugging Face repository and README identifies AuraFace-v1 as a possible rights-clearer *recognition encoder*, but not as a complete face-swap solution.

### Verified facts
- Upstream: `fal/AuraFace-v1`, repository metadata declares Apache-2.0 and contains ONNX assets including `glintr100.onnx` (about 261 MB), SCRFD detector assets, and a 5 MB landmark/detection component.
- The publisher describes the recognition model as ResNet-100 with Additive Angular Margin Loss (ArcFace).
- The publisher README states it was trained on commercially and publicly available data sources, and describes a commercial dataset; the dataset sources are not individually named in the README.
- The encoder produces a face identity embedding. A separately maintained INT8 conversion documents a 112×112 aligned RGB input and a 512-dimensional output, but that conversion is third-party and must not be treated as the exact upstream graph contract without inspecting the original ONNX file.
- The model card explicitly lists digital content creation and mobile applications among intended use cases. This is stronger provenance than a model whose weights are marked non-commercial research, but it is still necessary to preserve Apache-2.0 notices and verify the exact selected file and preprocessing before distribution.

### Compatibility decision
- AuraFace-v1 is **not** a face-swap generator. It can recognize/encode identity; it cannot synthesize the target face.
- It is **not a drop-in replacement** for GHOSTv2's default CVLFace ViT identity encoder. Equal embedding dimension (512) would not imply equal embedding space, feature distribution, alignment, or semantics.
- GHOSTv2's pretrained generator has been trained against its own identity encoder representation. Feeding AuraFace embeddings into it without a trained adapter is unsupported and is likely to produce incorrect identity conditioning.
- To use AuraFace with a generator, obtain/train a generator explicitly conditioned on AuraFace embeddings, or train and validate a learned embedding bridge using appropriately licensed/consented paired identity data. This is a separate model-training project.
- The upstream package contains a detector and recognizer, but does not provide an identity-conditioned face-swap generator in this model repository.

### Decision / next gate
1. Keep AuraFace-v1 on the approved-*candidate* list for source/target identity embedding and similarity diagnostics, subject to artifact-level inspection and Apache-2.0 notice handling.
2. Do not connect AuraFace to GHOSTv2 or label it as face-swap AI.
3. Continue searching for a complete generator with a documented permissive weight license, or scope a retraining plan around consented/licensed face data and AuraFace-compatible conditioning.
4. Before any Android integration, inspect the exact ONNX graph (node names, tensor types/shapes, preprocessing, output normalization), pin a source revision and SHA-256, and benchmark CPU latency/memory on Redmi K40 Gaming. Do not use the third-party INT8 hash/contract as if it were upstream-published.

Sources reviewed:
- AuraFace-v1 upstream model repository and declared license: https://huggingface.co/fal/AuraFace-v1
- AuraFace-v1 publisher README and training-data description: https://huggingface.co/fal/AuraFace-v1/blob/main/README.md
- Third-party INT8 conversion notes (reference only): https://huggingface.co/Dao-Dung/auraface-v1-int8
- AuraFace publisher announcement: https://huggingface.co/blog/isidentical/auraface


## AlphaFace full-swapper candidate audit (2026-12-02)

AlphaFace is the first recent candidate in this audit that appears to provide an actual identity-conditioned face-swap generator and a separate ONNX export path, rather than only a detector/recognizer.

### What the primary sources establish
- Official repository: `andrewyu90/Alphaface_Official`; repository code license is MIT.
- Official demo instructions download two separate files from Google Drive: the swapper checkpoint and an identity-encoder checkpoint. The demo config sets `embedding_size=512`, source face size 112, target face size 256, and identifies the encoder as `vit_b_fr_pgair.pt` with `id_network='vit_b'`.
- Official inference code loads the source image at 112×112, normalizes it to [-1,1], loads the target image at 256×256, and calls the model with target first and source second.
- The official repository README does not state a separate license for either downloaded checkpoint. MIT on the code repository does not by itself grant rights to those binary weights or their training data.
- FaceFusion's maintained model registry separately lists its `alphaface_256` ONNX asset with `license: Non-Commercial`, input size 256×256 and template `arcface_128`. This is a useful technical lead, but that ONNX conversion and its ArcFace input contract must not be conflated with the official demo's ViT-B identity encoder/checkpoint.

### Technical assessment for this Android app
- Unlike AuraFace, AlphaFace is a generator and could potentially satisfy the actual face-swap requirement.
- The official demo is CUDA/PyTorch-based and does not provide an official Android/ONNX export in the reviewed repository. FaceFusion maintains an ONNX asset, but its export provenance, exact input/output graph contract, and license notice need independent verification before use.
- There are therefore two distinct possible AlphaFace paths: (A) official PyTorch checkpoint + ViT-B identity encoder, requiring a new ONNX export and Android operator validation; or (B) FaceFusion's 256px ONNX variant + the matching ArcFace embedding contract. Do not mix the generator from one path with the identity encoder from the other.
- No official evidence yet proves either path runs on ONNX Runtime Android / Mali-G77, or that its memory and latency fit the Redmi K40 Gaming.

### Decision
1. Keep AlphaFace as a high-priority *personal-use feasibility candidate*, not as an approved bundled model.
2. The FaceFusion registry's Non-Commercial label may align with the user's stated personal/non-business purpose, but it is not a substitute for obtaining and reading the actual model terms. Do not redistribute its ONNX weights or publish an APK containing them until that permission is explicit.
3. Request/verify the exact terms for both official checkpoint files and the identity encoder training data. For the FaceFusion ONNX route, pin the exact artifact, hash, provenance, and matching ArcFace encoder license.
4. Next technical spike, if terms permit: obtain the candidate model through its official channel, inspect its actual ONNX graph, run CPU inference on a desktop reference fixture, compare against upstream PyTorch output, then test CPU ONNX Runtime on the Redmi K40 Gaming. Only after that implement the Kotlin image adapter.
5. Until a real source/target fixture produces a verified neural output, the app must continue to report that AI face swap is not yet implemented.

Sources reviewed:
- AlphaFace official repository and demo instructions: https://github.com/andrewyu90/Alphaface_Official
- AlphaFace official model configuration: https://github.com/andrewyu90/Alphaface_Official/blob/main/configs/alphaface_eval_demo.py
- AlphaFace official inference code: https://github.com/andrewyu90/Alphaface_Official/blob/main/eval.py
- FaceFusion AlphaFace ONNX model registry and Non-Commercial metadata: https://github.com/facefusion/facefusion/blob/master/facefusion/processors/modules/face_swapper/core.py
- AlphaFace paper: https://arxiv.org/abs/2601.16429


## AlphaFace checkpoint and ONNX contract deep-dive (2026-12-02)

This follow-up resolves several ambiguities in the earlier AlphaFace note. The official demo, FaceFusion ONNX package, and VisoMaster fused ONNX package are related but must be treated as distinct inference variants.

### Official PyTorch demo: the default identity path
Inspection of `Models/Swapper_AlphaFace.py` shows that `build_AlphaFace(...)` defaults to `new_id_model=False`. Therefore the default demo does **not** use the ViT-B encoder merely because the config contains `id_network='vit_b'`. It constructs:
- `ResNet_ID_encoder` with the official ResNet-50 ArcFace backbone loaded from `Models/arcface_w600k_r50_pytorch.pt`;
- a learned 512×512 linear identity projection loaded from `Models/emp.npy`;
- L2 normalization of the projected 512D embedding;
- the swapper generator, which accepts the target image and this projected source identity vector.

The optional ViT-B route is only selected when the caller explicitly sets `new_id_model=True`. This corrects the earlier note's implication that the ViT-B config was the default path.

### FaceFusion ONNX variant
The FaceFusion 3.9.0 model registry provides `alphaface_256.onnx` (listed as 556 MB) and marks it Non-Commercial. Its model options specify:
- model type `alphaface`;
- target crop size 256×256;
- target alignment template `arcface_128`;
- RGB/BGR conversion in the shared processor followed by NCHW float32 input normalized with mean 0 and standard deviation 1;
- ONNX input names `source` and `target` in the shared forward path.
The FaceFusion processor sends its raw 512D ArcFace recognition embedding to `source` for this model type, while the ONNX artifact is responsible for matching its trained identity-conditioning representation. The corresponding ArcFace recognizer asset is separately listed as Non-Commercial.

Important: FaceFusion's `alphaface_256.onnx` is not proven byte-identical to the separate VisoMaster fused ONNX file below. Do not assume that the input naming, embedded projection, graph structure, or hash is interchangeable.

### VisoMaster fused ONNX variant (independent reference)
The VisoMaster-Fusion implementation documents a separate `alphaface_swapper_fused_norm.onnx` (~529 MiB) with explicit I/O binding:
- `target`: float32 `[1,3,256,256]`;
- `source_embedding`: float32 `[1,512]`;
- `output`: float32 `[1,3,256,256]`.
That implementation loads an external `emp.npy` matrix of shape 512×512, multiplies the W600K ArcFace embedding by the matrix, then L2-normalizes it before inference. Its documentation reports a symbolic-shape issue in TensorRT and uses ONNX symbolic shape inference to annotate the graph. This is a useful export/inference reference, not evidence that FaceFusion's 556 MB file has the same contract.

### Rights and device assessment
- FaceFusion's registry labels its AlphaFace swapper Non-Commercial; its ArcFace recognition asset is also labelled Non-Commercial. This appears aligned with the stated personal, non-business purpose, but it is not permission to redistribute those weights or publish a combined APK for others.
- Official AlphaFace repository code is MIT. The separately downloaded official swapper checkpoint and ArcFace weights do not have separate weight-license statements in the reviewed README; do not treat the code license as automatically covering those binaries.
- The FaceFusion ONNX artifact is large (556 MB). A model this size may be usable with 12 GB physical RAM, but that does not establish Android process memory headroom or Mali-G77 compatibility. CPU latency, peak resident memory, thermal throttling, and repeated-run stability must be measured on the actual phone.
- ONNX Runtime CPU support is the first test target. No NNAPI/Vulkan claim is made; the graph must first be inspected and run successfully on CPU.

### Updated implementation decision
Prefer testing the FaceFusion 3.9.0 AlphaFace ONNX variant as the first personal-use proof of concept because it has a published ONNX artifact, documented Non-Commercial asset metadata, and a reference pipeline. Before writing the Kotlin adapter:
1. Pin the exact model repository revision and retrieve the official hash file; independently verify the full ONNX SHA-256 after download (the 8-byte `.hash` sidecar is not itself a full SHA-256 digest).
2. Inspect the actual ONNX graph with ONNX Runtime/onnx tooling and record every input/output name, type, rank, shape, and embedded initializers.
3. Confirm the 512D source embedding preprocessing and whether the identity projection is embedded in this exact graph; do not borrow VisoMaster's external EMAP unless graph inspection proves it is required.
4. Build fixed source/target fixtures and compare the Android CPU output against the FaceFusion reference implementation.
5. Only after numerical and visual checks, wire a still-image adapter into the app. Keep video disabled until image inference passes on Redmi K40 Gaming.

No model was downloaded, no ONNX graph was inspected, no inference was run, and no new APK was built in this audit.

Sources reviewed:
- Official AlphaFace model construction and default encoder path: https://github.com/andrewyu90/Alphaface_Official/blob/main/Models/Swapper_AlphaFace.py
- Official AlphaFace evaluation configuration: https://github.com/andrewyu90/Alphaface_Official/blob/main/configs/alphaface_eval_demo.py
- FaceFusion AlphaFace model registry and preprocessing/inference path: https://github.com/facefusion/facefusion/blob/master/facefusion/processors/modules/face_swapper/core.py
- FaceFusion ArcFace recognizer and embedding preprocessing: https://github.com/facefusion/facefusion/blob/master/facefusion/face_recognizer.py
- FaceFusion model asset repository (556 MB ONNX and 8-byte hash sidecar): https://huggingface.co/facefusion/models-3.9.0/tree/main
- VisoMaster fused AlphaFace implementation and explicit I/O binding: https://github.com/VisoMasterFusion/VisoMaster-Fusion/blob/main/app/processors/face_swappers.py
- VisoMaster AlphaFace export and shape-inference notes: https://github.com/VisoMasterFusion/VisoMaster-Fusion/blob/main/docs/alphaface.md


### Hash sidecar clarification (verified from FaceFusion source)

The 8-character `alphaface_256.hash` sidecar is specifically a CRC32 checksum, not a truncated SHA-256. FaceFusion's `facefusion/hash_helper.py` implements `create_hash(content)` as `zlib.crc32(content)` formatted as eight lowercase hexadecimal characters, then compares that value with the sidecar. Therefore the sidecar is useful for matching FaceFusion's download check, but it is not sufficient as the app's cryptographic integrity pin. The Android model manager must calculate and pin a full SHA-256 independently after obtaining the exact ONNX artifact; do not label `e73fddf3` as SHA-256.


### Unresolved identity-projection discrepancy — blocking gate

The official PyTorch demo applies the learned `emp.npy` projection and L2 normalization before passing the identity vector to the swapper. FaceFusion's current generic AlphaFace branch passes the raw 512D ArcFace embedding to the ONNX input named `source`. A separate VisoMaster fused export explicitly applies an external 512×512 `emp.npy` projection before feeding `source_embedding`. These are not yet reconciled by inspection of the FaceFusion ONNX graph. The FaceFusion artifact may embed the projection internally, or its wrapper/model pairing may encode a different export convention; source code alone does not prove which. Treat this as a hard stop: inspect ONNX nodes/initializers and run reference parity tests before implementing the adapter. Never feed raw ArcFace vectors into a graph that expects the projected AlphaFace identity code.


## AlphaFace source-embedding contract conflict — confirmed from current implementations (2026-12-02)

A direct source review now confirms a concrete incompatibility between the FaceFusion and VisoMaster AlphaFace paths:

- FaceFusion's `prepare_source_embedding()` has a dedicated `alphaface` branch that reshapes `source_face.embedding` to `[1,512]` and returns it unchanged. `forward_swap_face()` then passes this as the ONNX input named `source`. FaceFusion's ArcFace encoder supplies the raw W600K embedding; no `emp.npy` multiplication is performed in that path.
- VisoMaster explicitly states that its AlphaFace ONNX graph does not embed the projection matrix, loads `emp.npy` with shape 512×512, multiplies the raw W600K ArcFace embedding by it, and L2-normalizes the projected vector before inference. Its model input is named `source_embedding`, not FaceFusion's `source`.
- These implementations are not interchangeable merely because both call the model AlphaFace. They may use different exports/packaging or different graph contents. The FaceFusion graph's internal initializers must be inspected before asserting that it contains the identity projection. No such inspection has been performed yet.

### Consequence
The previous recommendation to treat the FaceFusion ONNX artifact as the first Android proof of concept is now conditional, not an implementation-ready choice. We must not feed raw ArcFace embeddings to it on the assumption that FaceFusion's wrapper is correct for a standalone Android port, nor apply VisoMaster's external matrix to it without evidence. This is a blocking contract question.

### Exact next validation
1. Obtain the FaceFusion ONNX file and its paired FaceFusion reference environment.
2. Inspect graph inputs/outputs and initializers; search for the learned 512×512 projection or an equivalent projection subgraph.
3. Compare three cases on fixed consented fixtures: raw ArcFace input, externally projected+normalized input, and FaceFusion's own reference output.
4. Compare the ONNX output numerically and visually with the FaceFusion reference. If raw embeddings only work because a specific projection is embedded in this exact file, document that graph evidence and pin the file hash.
5. If the ONNX graph lacks the projection and the FaceFusion wrapper really sends raw embeddings, treat this as a likely upstream integration defect; do not copy that behavior into the Android app.

Source evidence:
- FaceFusion's `prepare_source_embedding` and `forward_swap_face`: https://github.com/facefusion/facefusion/blob/master/facefusion/processors/modules/face_swapper/core.py
- VisoMaster's explicit `emp.npy` projection, validation, and normalization: https://github.com/VisoMasterFusion/VisoMaster-Fusion/blob/main/app/processors/face_swappers.py
- VisoMaster AlphaFace export notes: https://github.com/VisoMasterFusion/VisoMaster-Fusion/blob/main/docs/alphaface.md


### Version pin for the FaceFusion reference wrapper

The behavior above was verified against the immutable FaceFusion `3.9.0` tag, not only the moving `master` branch. At tag `3.9.0`, `prepare_source_embedding()` explicitly returns the raw `source_face.embedding.reshape((1, -1))` for model type `alphaface`. The file blob SHA reported by GitHub for that tagged source is `08055e3d34b90a07e145fb37ae4f0011f882ff26`. The paired model repository currently exposes the 556 MB ONNX asset and an 8-byte CRC32 sidecar value `e73fddf3`; this is a transport/reference integrity check, not a cryptographic SHA-256 pin. Keep the model graph's actual input metadata and projection behavior unresolved until the ONNX itself is inspected.

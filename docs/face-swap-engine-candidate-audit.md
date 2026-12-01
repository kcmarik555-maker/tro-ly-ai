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

## Decision

Proceed with a small feasibility spike on the non-Qualcomm ncnn/Vulkan path only after the license review. First acceptance target: one 512px still-image swap on the actual Redmi K40 Gaming, with correct face detection, no crash, and a saved output. Video is a later milestone. No claim of Face Swap support until this passes.
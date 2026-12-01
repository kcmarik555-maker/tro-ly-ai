# MobileI2V Android readiness

Status: checkpoint download support exists; Android inference is not integrated.

## Existing app behavior

- The app stores the checkpoint at `filesDir/video_models/MobileI2V/hybrid_371.pth`.
- The download manager fetches the official Hugging Face checkpoint and checks that the file is larger than 500 MB.
- The app reports explicitly that the downloaded `.pth` is an experimental weight file and cannot yet generate video in the APK.
- The checkpoint is not a GGUF model and cannot be loaded by llama.cpp.
- MobileI2V is image-to-video generation, not face replacement. It could be used after a separate Face Swap photo stage, but it does not replace the Face Swap engine.

## Integration work still required

1. Pin and audit the upstream MobileI2V source, model/config licenses, and all required model assets.
2. Identify/export the complete inference graph: text encoder/tokenizer, denoising network, image/video VAE components, scheduler and decoder. The single `hybrid_371.pth` checkpoint is not a complete Android runtime package.
3. Choose and validate an Android execution backend (for example ONNX Runtime with a reproducible conversion pipeline); do not assume the upstream iOS Core ML deployment is reusable on Android.
4. Implement memory-bounded inference, cancellation, thermal/battery handling, frame assembly, audio policy, and MP4 export.
5. Benchmark and validate on the Redmi K40 Gaming / Dimensity 1200 before enabling the Generate action.
6. Add automated tests for model integrity, missing assets, low storage, interrupted inference, and output video validity.

## Release rule

Do not label the model as ready and do not enable a functional Generate button until the full pipeline has produced and exported a playable MP4 on the target Android device. Keep the existing checkpoint; do not ask the user to download it again unless its integrity check fails.

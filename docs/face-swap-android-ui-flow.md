# Face Swap Android UI flow (first release)

Status: WebView prototype shows imported photo/video thumbnails and file status. Android debug build succeeded on 2026-12-01 (commit 8d3f4e1); Mali Vulkan library packaging passed. Device verification on Redmi K40 Gaming is still pending. This is not yet a completed Face Swap engine.

Target: Redmi K40 Gaming (Android 12), local photo/video processing using ncnn CPU/Vulkan where validated.

## Navigation
- Home: Photo swap, Video swap, Model manager, Settings.
- Keep one clear primary action per screen; no account, cloud, or upload requirement.
- Processing is disabled until required models pass integrity verification.

## Photo workflow
1. Pick source face image through Android photo picker.
2. Preview source; allow crop/rotate only if supported by the actual pipeline. Do not promise unsupported edits.
3. Pick target image.
4. Preview target and detected face boxes; let user select a target face (default first detected face).
5. Optional enhancer setting is off by default.
6. Choose performance mode: Auto (default), CPU, Vulkan/GPU (only if device validation confirms stability).
7. Confirm and start. Show progress phases (loading models, detecting, aligning, swapping, blending, safety check, saving) only if those phases are emitted by the real pipeline.
8. Result screen: before/after comparison, save/export, share via Android Sharesheet, retry, return.
9. Save uses scoped storage/MediaStore and user-visible permission behavior; do not expose internal app paths.

## Video workflow
1. Select video using Android picker.
2. Select source face image.
4. Show video metadata: duration, resolution, estimated output size if estimate is reliable.
5. Allow output resolution/FPS options only when supported; default to source settings.
6. Target-face selector and short preview clip before full render, if supported.
7. Show frame progress, elapsed time, cancel action. Cancellation must stop codec and native pipeline safely.
8. Save output to user-selected destination or MediaStore; keep source untouched.
9. Recoverable errors: unsupported codec, no face, multiple faces, low storage, model missing/corrupt, GPU failure, export failure.

## Performance modes
- Auto: GPU/Vulkan if device/backend checks and a short self-test succeed; otherwise CPU fallback.
- CPU: deterministic fallback, conservative memory use.
- GPU/Vulkan: option shown only after validation on target GPU; include warning that some effects may be slower or unstable.
- Do not claim GPU acceleration merely because Vulkan is available. Compare performance and output consistency on the device.

## Safety and privacy UI
- Processing is on-device and offline after model setup; verify this claim with network instrumentation before release.
- Source/target media stays local. No upload analytics or face embeddings sent remotely.
- Add a concise reminder to use media with permission and avoid misleading or non-consensual use.
- No LAN API or remote processing in first release.

## Error handling
- Never leave a partially exported file as a completed result.
- Preserve original media.
- On processing cancellation, release decoder/encoder, native model, GPU and temporary-file resources.
- Explain errors in plain Vietnamese and offer a retry only when safe.

## Acceptance checklist
- [ ] Picker and permissions work on Android 12.
- [ ] Source and target previews render immediately after each selection, with orientation respected and filenames visible.\n- [ ] Video selection shows a frame thumbnail, filename, metadata, and a working play-preview action.\n- [ ] Clearing a session removes all stale thumbnails and filenames.
- [ ] Face selection maps to correct detected target.
- [ ] Photo pipeline produces valid image and preserves source.
- [ ] Video codec failures are handled and resources are released.
- [ ] Cancel works during each processing stage.
- [ ] Auto mode falls back only after a real backend self-test failure.
- [ ] CPU/GPU mode labels reflect measured validation.
- [ ] Output saved with correct metadata and visible in gallery.
- [ ] Offline processing verified by blocking network access.
- [ ] Accessibility labels, Vietnamese strings, and large text work.

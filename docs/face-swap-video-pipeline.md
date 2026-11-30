# Face Swap video pipeline — implementation contract

Status: input selection/private-cache validation, prototype decode → EGL render → AVC/MP4 output, and initial optional AAC passthrough wiring are present. Frame-level face replacement, UI integration, and gallery export are NOT implemented. AAC passthrough and A/V synchronization are not yet validated on target devices.

## Supported input in the current preparation stage

- The picker accepts video providers using generic MIME labels (`video/*`); the importer then checks the ISO-BMFF/MP4 `ftyp` box and requires Android `MediaExtractor` to parse a video track. Non-MP4 selections are rejected. Provider MIME labels are not trusted as the sole validator.
- Maximum source file: 500 MiB.
- Maximum duration: 10 minutes.
- Maximum display dimensions after applying 90°/270° rotation: 3840 × 2160. Rotation metadata is retained in the request.
- Source face image is imported and validated through `FaceSwapImageImporter`.
- Video bytes are copied with a bounded streaming buffer into app-private cache.
- Container metadata is read with `MediaMetadataRetriever` (duration, coded dimensions, rotation).
- Actual tracks are enumerated with `MediaExtractor`; the importer requires a video track and records video/audio MIME types plus frame rate when available. For the first audio-passthrough design, it also records the audio track index, sample rate, channel count, and AAC profile when present. It marks only AAC with valid sample-rate/channel metadata, a recognized LC, HE, or HE-PS profile, and non-empty `csd-0` codec-specific data as a passthrough candidate; missing or unknown profiles/configuration are conservatively ineligible. The pipeline has initial sample-copy wiring for this candidate, but the flag does not guarantee that a particular device/container combination will mux successfully.
- MP4 signature check is a lightweight container pre-check, not a full structural/security validation; `MediaExtractor` probing remains required.
- Track probing is metadata-only: it does not decode or transform frames.
- Temporary video is deleted on any copy/probe/validation failure.

These are intake limits, not a promise that every 4K/10-minute video can be processed on the device. Actual limits must be tightened after memory, thermal, and sustained-performance tests on Dimensity 1200.

## Decoder prototype now present

`FaceSwapVideoDecoder` is a bounded, synchronous prototype that selects the first video track, enumerates platform decoders advertising flexible YUV420 output, and retries another candidate when codec creation/configuration/start fails. It delivers one `Image` at a time to a callback. Each callback also receives presentation timestamp, decoded image dimensions, and the source rotation metadata supplied by the caller (normally `Request.rotationDegrees` from `FaceSwapVideoImporter`). The decoder does not physically rotate pixels; the future processing/encoding stage must apply or preserve this metadata deliberately. The callback must consume the image synchronously; the decoder closes it and releases the codec output buffer before continuing. It has cancellation, rejects negative or non-increasing decoded presentation timestamps before forwarding a frame (the MP4 muxer requires per-track monotonic timestamps), and enforces a hard frame-count ceiling (18,000). It probes for one additional decoded frame before declaring the ceiling reached, so a source containing exactly the allowed number of frames is not incorrectly reported as truncated. A cancellation already pending when `decode()` is entered returns immediately before opening the source or allocating a codec. Cleanup of codec and extractor resources is best-effort in `finally`, so a cleanup exception does not mask the original decode result/failure.

This prototype is not wired into the UI or Face Swap model pipeline. A cancellation requested just before `decode()` starts is preserved; the owner must call `resetCancellation()` while no decode is running before reusing the decoder for a new job. `getOutputImage()` is treated as the authoritative runtime check for image output rather than rejecting a codec solely from its reported output color-format integer. Codec support varies by device and file; flexible-YUV behavior, rotation handling, timestamps, variable frame rate (including files with duplicate or non-monotonic timestamps, which are now rejected), and sustained performance still require Android build and device tests.

## MP4 muxer prototype now present

`FaceSwapMp4Muxer` is a transactional muxing helper for samples that have already been encoded by `MediaCodec`. The caller MUST pass an app-private output directory (for example, a dedicated directory beneath `Context.getFilesDir()`); the class checks writability but cannot prove directory privacy. It creates a unique MP4 path, requires at least one written video sample, optionally accepts an audio track (and rejects finalization if that declared track received no samples), starts only after track formats are registered, checks sample bounds and per-track increasing presentation timestamps, counts written video/audio samples for diagnostics, enforces a configurable output-size ceiling (default 1 GiB), and deletes partial output on abort/failure. A file is returned only after `finish()` successfully stops and releases the muxer.

This helper does not encode decoded YUV frames and is not connected to the UI. The current pipeline supplies encoded AAC samples through a separate reader when requested; global A/V interleave quality and synchronization remain unverified. Callers still need face processing, robust audio compatibility handling, and cancellation across the complete job. Timestamp monotonicity and muxer behavior must be verified with real MediaCodec outputs on target devices.

## AAC source-sample reader prototype now present

`FaceSwapAudioPassthroughReader` opens the selected audio track in a separate `MediaExtractor`, verifies that the indexed track is AAC, allocates one reusable direct buffer using the declared maximum input size (bounded to 8 MiB, with a 64 KiB minimum), and returns one compressed sample plus its timestamp/flags at a time. The caller must synchronously mux each sample before requesting the next one, then call `advance()`. It rejects invalid/non-increasing timestamps, encrypted samples, and oversized/empty samples. `readNext(maxPresentationTimeUs)` compares the sample's presentation-time start only (inclusive) with the supplied boundary; it does not know the compressed AAC frame's decoded duration and therefore cannot trim a final AAC frame that overlaps the video end. The caller remains responsible for advancing the extractor after each consumed sample and for choosing a correct duration boundary. The extractor is released on close. It does not decode or re-encode audio. `FaceSwapVideoPipeline.process()` now accepts an optional audio track index and imported video duration; when both are supplied it opens this reader, registers the source AAC format with the encoder, copies samples up to each decoded video-frame timestamp, then flushes remaining samples up to the imported duration. Each sample is synchronously written before the reader advances, and the encoder waits a bounded time for the video output format before the first audio write. This is an initial passthrough wiring only: the current loop preserves timestamp order within each track but does not implement a global two-track scheduler. It does not prove AAC bitstream compatibility, account for edit lists/priming or encoder delay, guarantee global A/V interleave ordering or perceptual synchronization, or handle every container/device quirk. The duration cutoff is based on AAC sample start timestamps, so the final compressed AAC frame may extend slightly beyond the video timeline. If no compatible AAC samples are available, mux finalization fails rather than silently producing a declared empty audio track.

## Synchronous video pipeline prototype now present

`FaceSwapVideoPipeline` now wires the existing decoder, EGL renderer, AVC Surface encoder, and MP4 muxer into a synchronous worker-thread flow. It passes each decoded `Image` directly to the renderer during the decoder callback (so the image is not retained after the callback), drains encoder output after each rendered frame, destroys EGL resources on their owning thread while retaining the encoder input `Surface`, then signals encoder EOS, drains output, finalizes the MP4, and lets the encoder release its owned `Surface`. Cancellation is requested cross-thread but codec/EGL cleanup remains on the processing thread. The result reports output path, decoded frame count, last source timestamp, and whether the configured frame cap was reached. The orchestrator now rejects a job when the decoder reaches that cap instead of silently returning a potentially truncated MP4. The `process(FaceSwapVideoImporter.Request)` entry point also refuses a source with an audio track that is not eligible for AAC passthrough, so the caller must obtain explicit user consent before choosing a video-only export; the lower-level path-based overload remains available for controlled internal use.

This prototype performs a video transcode/render pass without face detection or replacement. It can optionally copy eligible AAC source samples through the initial passthrough path, but that path is not yet proven to preserve synchronization across source/container/device variants. It does not publish to MediaStore and is not wired to the UI. It uses the currently documented BT.601 limited-range shader assumption and repacks YUV planes per frame. Do not present the unchanged-frame output as a completed Face Swap result; jobs without the optional AAC arguments produce silent output. Build and device validation are still required; in particular verify Kotlin compilation, codec capability selection, color conversion, orientation/crop, timestamp monotonicity, cancellation during codec stalls, EOS/muxer behavior, storage limits, and sustained thermal performance.

## GLES2 EGL YUV renderer prototype now present

`FaceSwapEglRenderer` now provides a synchronous `Image.YUV_420_888` to encoder-Surface rendering prototype. It reads the three planes while the decoder callback is active, honors row stride, pixel stride, and `cropRect`, uploads luma/chroma textures, applies the supplied 0/90/180/270-degree rotation, fits the frame to the encoder dimensions, sets EGL presentation time, and swaps the EGL window surface. It requires construction, every `render()` call, `closeEgl()`, and `close()` on the same dedicated GL thread. `closeEgl()` destroys EGL resources but deliberately retains the encoder input `Surface` through EOS draining; the encoder owns and releases that `Surface` after `finish()` or abort.

Important limitations: the shader currently assumes limited-range BT.601; it does not yet inspect `MediaFormat` color standard/range/transfer metadata, so color accuracy across source videos is not guaranteed. The plane-to-texture path reuses direct Y/U/V buffers between frames to avoid repeated large direct-memory allocations, but it still repacks every pixel on the CPU and uploads each plane with GLES texture calls; 4K throughput may remain CPU/memory-bandwidth intensive. It does not implement face processing, asynchronous queues, audio, EGL context recovery, or thermal adaptation. This renderer and the AVC encoder are prototypes only; compile, GL correctness, color bars, rotation/crop, EOS, and sustained-device tests are still required before wiring them into the app.

## AVC surface encoder prototype now present

`FaceSwapSurfaceVideoEncoder` is a first-stage AVC encoder wrapper with optional source-AAC track support. It enumerates regular platform encoders advertising `COLOR_FormatSurface` and retries candidates when creation/configuration/start fails, configures bounded even dimensions plus caller-supplied frame rate/bitrate, exposes the encoder input `Surface`, drains encoded output, registers the output format with `FaceSwapMp4Muxer`, and finalizes on input EOS. The caller may optionally supply a source-audio `MediaFormat`; the encoder independently rejects formats unless they identify AAC with a valid sample rate (8–192 kHz), channel count (1–8), and recognized LC/HE/HE-PS profile. It also requires non-empty AAC codec-specific data (`csd-0`) before accepting the format, because an AAC MIME/profile declaration alone is insufficient for reliable MP4 track setup. It registers that track before starting the muxer when the video output format arrives, and exposes `writeAudioSample()` for already-encoded samples. This format check is only a conservative metadata gate, not proof that the source samples are compatible with the output MP4 or device muxer. The caller remains responsible for extracting/copying/interleaving audio by timestamp; the current pipeline does not call this interface. The caller must render frames to that surface through EGL and call `drain()` while producing frames; after the final EGL swap it calls `finish()`. The output directory must be app-private. The class does not implement EGL, YUV plane conversion, audio decoding/encoding, face processing, or MediaStore publication. It is not connected to the UI or decoder, and its codec lifecycle, buffer flags, timestamp behavior, and EOS handling still require build and device tests.

## Video encoder / EGL integration contract (next implementation stage)

For broad Android codec compatibility, prefer a surface-input video encoder rather than assuming a hardware encoder accepts arbitrary flexible-YUV input:

1. Query `MediaCodecList` for an encoder supporting the selected output MIME (initial target: `video/avc`) and `COLOR_FormatSurface`. Treat capability discovery as advisory; configuration and `createInputSurface()` are the runtime checks.
2. Configure the encoder with bounded output dimensions, a bitrate derived from dimensions/frame rate and clamped to a product limit, a supported frame rate, and a key-frame interval. Do not blindly reuse source dimensions above the importer limit or request unsupported profiles/levels.
3. Create the encoder input `Surface`, then an EGL display/context/window surface bound to it. Keep EGL resources on one dedicated GL thread and make the context current only there.
4. Convert each decoded `Image` into a GL texture using a tested YUV-to-RGB path that respects `Image` plane row/pixel strides and crop rectangle. Do not assume tightly packed planes. Apply source rotation and output scaling in the shader; avoid CPU full-frame bitmap copies.
5. Render one processed frame, set EGL presentation time from the source presentation timestamp (microseconds converted to nanoseconds), then swap buffers. Preserve monotonic timestamps; handle variable-frame-rate input without synthesizing a constant cadence unless explicitly intended.
6. Drain encoder output concurrently with rendering. On `INFO_OUTPUT_FORMAT_CHANGED`, register the video track with the muxer before writing encoded samples. Ignore codec-config/zero-sized buffers as appropriate; write valid samples with their original `BufferInfo` flags and timestamps. Signal end-of-input-stream only after the final frame has been submitted, then drain through output EOS.
7. Only call muxer `start()` after all intended track formats (video and optional audio) have been registered. For the optional AAC path, both intended formats are registered before muxer start. Audio compatibility and timestamp/interleaving behavior remain provisional; do not block video muxing indefinitely waiting for an audio format.
8. On cancellation or any failure, stop feeding frames, signal/drain or release the encoder safely, release EGL surface/context/display on the GL thread, abort the muxer, and delete the incomplete output. Publish only after muxer finalization succeeds.

A `Surface` encoder avoids dependence on encoder-side YUV input, but does not remove the need to validate decoder `Image` plane layouts, EGL behavior, codec support, timestamp handling, and sustained thermal performance on the actual Redmi K40 Gaming. The current encoder/EGL/pipeline code is prototype implementation, not device-validated production functionality.
## Required processing design

1. Probe video tracks, rotation, frame rate, duration, dimensions, and audio track before creating output.
2. Use `FaceSwapVideoDecoder` as an unintegrated starting point for Android `MediaExtractor` + `MediaCodec`; do not decode the entire video into a bitmap array.
3. Keep frame processing synchronous initially (one live `Image`); if pipelining is later added, use a bounded frame queue (initial target: 2–3 frames) and explicit cancellation/back-pressure.
4. Detect a face on key/sample frames, then track the same face between detections. Re-detect after tracking confidence drops, scene cuts, or a configurable interval.
5. Run alignment, identity embedding, swap model, and blending on the selected frame. Reuse model sessions and preallocated buffers; avoid per-frame model reload.
6. GPU/Vulkan is opt-in only after runtime capability and correctness checks. Auto mode must fall back to CPU on initialization failure or validation mismatch. CPU mode must never attempt Vulkan.
7. Encode video with `MediaCodec` to a unique MP4 in app-private output storage. Feed encoded samples to `FaceSwapMp4Muxer` only after its track formats are registered. Preserve source rotation and sensible output dimensions/bitrate.
8. Mux original audio only when a compatible audio track exists and timestamps can be preserved. The prototype includes bounded AAC sample extraction and passthrough, but it does not yet prove compatibility with all AAC profiles, edit lists, priming/encoder delay, or global A/V interleaving. If audio cannot be copied safely, tell the user before export or provide an explicit silent-video option; never silently claim audio was preserved.
9. Release decoder, encoder, muxer, image, and native resources in `finally`. Delete partial output on cancellation/failure.
10. Publish only completed output via MediaStore after successful finalization. Do not overwrite the source file.

## Privacy and resource controls

- No LAN/HTTP service or remote upload.
- Unique per-job cache directories; no shared fixed filenames.
- User-visible progress, cancel action, estimated storage check, and cleanup.
- Enforce duration, byte, dimension, and decoded-frame limits before allocating large buffers.
- Stop safely on thermal/resource pressure; report that processing was interrupted.
- Do not retain source videos or face images after the user clears the session or the job cleanup runs.

## Acceptance tests before claiming video Face Swap works

- Portrait and landscape MP4; rotation metadata; variable frame rate.
- No-face, multiple-face, and face-occlusion sequences.
- Audio and no-audio inputs; audio/video sync after export.
- Cancellation during decode, inference, encode, and mux.
- Malformed MP4, truncated file, oversized file, duration/dimension limits.
- Long sustained run on Redmi K40 Gaming / Dimensity 1200: memory ceiling, thermal throttling, frame throughput, battery use.
- CPU-only and Vulkan modes; compare output correctness and fallback behavior.

## Current limitation

The app currently lets the user select and validate an MP4 and reports its metadata. A separate, not-yet-wired prototype can decode, render unchanged frames, and encode an MP4 into app-private storage; an optional initial AAC passthrough path is present when the caller supplies an eligible source track. This is not yet device-validated for AAC compatibility or A/V synchronization. It does not yet swap faces in video, integrate with the UI, or export a result to the gallery.
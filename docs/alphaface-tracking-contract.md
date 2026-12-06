# AlphaFace video tracking contract

Status: source-level audit of `AlphaFaceVideoFrameProcessor.kt` on
`feature/face-swap-dimensity1200`, 2026-12-06. This is an implementation
contract, not a claim of visual validation or target-device performance.

## What the current implementation actually does

1. Opens SCRFD, ArcFace, and AlphaFace ONNX sessions once for a processing job;
   computes the source identity embedding once.
2. The user selects 1–5 target detections on the first decoded frame. Those
   selections receive stable internal track IDs.
3. On subsequent frames, computes ArcFace embeddings for detections and scores
   candidate matches using identity similarity plus motion-predicted geometry.
   It solves the complete track-to-detection assignment globally; detector list
   order is not used as identity.
4. Updates track motion and a smoothed identity descriptor after a match. When
   a track is missed, it clears stale alignment/mesh geometry and temporal
   color/mask smoothing state, but retains the identity descriptor temporarily
   for possible reacquisition.
5. Expires a missing track before association when its configured frame/time
   retention policy is exceeded. This prevents a long-absent identity from
   being revived by similarity alone.
6. Runs Face Mesh and associates mesh results to detections. In strict mode,
   missing/invalid Face Mesh prevents compositing rather than silently using an
   oval fallback.
7. The frame result reports swapped and temporarily lost track IDs. The export
   guard currently rejects a frame unless every selected track was swapped.

## Important distinction: tracking reacquisition is not occlusion reconstruction

The processor can reacquire a temporarily missed track if identity and motion
evidence produce a confident assignment. That does **not** mean it reconstructs
a face through an occluder. It does not maintain an occlusion matte or synthesize
the hidden region. The current export guard still aborts on any frame where a
selected track is not swapped. Do not relax that guard merely to make exports
finish: doing so can expose the original face or paint over a hand, hair, or
foreground object.

## Next implementation gates

- Add a consented, local-only regression fixture with pinned model files,
  deterministic preprocessing, and known source/target frame pairs. Store
  aggregate metrics and failure reasons; do not persist biometric embeddings.
- Test identity stability on short clips containing multiple selected faces,
  crossings, profile turns, partial/full occlusion, detector misses, and scene
  cuts. Include negative cases where two people look similar.
- Before permitting a short missed-frame gap in export, implement and test an
  occlusion-aware compositing path. It must preserve foreground occluders and
  never transfer a selected identity to an ambiguous detection. Until then,
  fail closed.
- Profile SCRFD, ArcFace, AlphaFace, Face Mesh, YUV conversion, and compositing
  separately on the Redmi K40 Gaming (Dimensity 1200). Record sustained FPS,
  peak memory, thermal throttling, and failure rate. Do not infer NNAPI/Mali
  acceleration from API availability.
- Validate exported MP4 independently: decode/playback, duration, rotation,
  color range, variable frame rate timestamps, AAC compatibility, A/V sync,
  cancellation cleanup, and gallery publication.

## Release criteria

A successful Gradle build or unit-test run proves only source/build-level
correctness. It does not prove face identity stability, natural blending,
occlusion handling, audio synchronization, or acceptable performance. Do not
label an APK as release-ready until the regression set and target-device checks
above pass and the resulting APK has been built from the verified commit.

# Face Swap model inventory and storage manager

Status: design specification only. This catalog is based on the model roles identified during source review. Exact upstream filenames, model revision IDs, hashes, byte sizes, and licenses must be imported from a reviewed immutable release before implementation. Do not guess them or bundle models based on this table.

Target first release: Redmi K40 Gaming (Dimensity 1200 / Mali-G77), ncnn backend, CPU fallback. No Qualcomm/QNN model tiers.

## Model roles

| Role | Model family identified in upstream ncnn path | First-release status | Why |
|---|---|---|---|
| Face detection | YOLOFace | Required | Locate face(s) in source and target |
| Landmark estimation | 2DFAN | Required | Face alignment/landmark coordinates |
| Face recognition/embedding | ArcFace | Required | Identity representation used by swap pipeline |
| Face swapper | HyperSwap | Required | Main face replacement model |
| Content safety gate | NSFW gate | Required | Safety check; must fail closed on error |
| Face enhancer | GPEN | Optional, user-controlled | Improves output quality but costs memory/time |

Required/optional classification is a proposed first-release policy, not a claim that every upstream pipeline configuration requires all these files. Verify the actual dependency graph and manifest entries before implementing the catalog.

## Catalog requirements

Each model record must include:
- Stable internal ID and role.
- Exact upstream filename and immutable release/revision.
- Expected SHA-256 pinned in reviewed source.
- Exact byte size and maximum allowed download size.
- Source URL and allowed final host(s).
- License identifier, source link, redistribution status, and review notes.
- Whether required for the default photo/video workflow or optional.
- CPU/Vulkan support and known accuracy constraints (only when validated).
- Model format/version compatibility and app version range.

The app must reject unknown IDs, unknown files, missing hashes, missing license metadata, unreviewed model revisions, or oversized entries. It should not allow the remote manifest to add a new model to the release catalog.

## Storage layout (private app storage)

Suggested structure under app-private files directory:
```
models/
  catalog-version.json
  detector/
    yolo-face.model
  landmarks/
    2dfan.model
  recognition/
    arcface.model
  swapper/
    hyperswap.model
  safety/
    nsfw-gate.model
  enhancer/
    gpen.model
  staging/
    <random-download-id>.part
  quarantine/
    <random-id>.bad
```

This is an illustrative layout only. Use the exact upstream ncnn parameter/weight pairs (for example .param and .bin) and filenames from the pinned source; do not rename files if the loader expects fixed names. Store files in app-private storage, not shared Downloads. Atomic promotion from staging should only occur after checksum verification.

## Storage manager states

- Missing: model absent; offer download.
- Downloading: progress visible; cancel enabled.
- Verifying: hash is being checked.
- Ready: exact pinned files exist and integrity check passed.
- Invalid: hash, size, format or version mismatch; do not load.
- Quarantined: moved aside for diagnosis or safely deleted, user informed.
- Deleting: unload pipeline first; remove only model files owned by this app.
- Error: display non-sensitive reason; retry is user-controlled.

## UI behavior

1. Show an overall required-model status and estimated total storage.
2. Show each required model separately with size, license/source, status and hash result.
3. Offer one button to download required models; downloads sequentially for memory/storage stability.
4. Optional GPEN enhancer has its own toggle/download action and is off by default on low-memory mode.
5. Offer per-model delete and delete-all-models actions with confirmation. Never delete model files while the native pipeline is using them.
6. If any required model is missing or invalid, disable processing and explain what is missing; do not silently substitute an unknown model.
7. Do not expose Qualcomm/QNN tiers, HTP, DSP, Hexagon, or unofficial mirrors.
8. After all required models are verified, support a clear offline mode. Processing screen should display a network-offline indicator where possible.

## Low-storage and cleanup policy

- Check free disk before download and before export. Require space for model, staging copy, and output estimate.
- Do not delete a verified model automatically to make room. Ask the user and explain what will be removed.
- Downloads are sequential; cap concurrent downloads at one.
- Cancel/delete should remove staging files only, not a previously valid model.
- For optional models, allow remove without affecting the required-model status.
- Keep only the current pinned catalog unless a migration plan explicitly supports older versions.
- On app upgrade, verify existing files before reuse; re-download only the invalid or version-mismatched files.
- Do not log full media paths or face-derived data.

## Proposed first-release download set

Required:
1. Detector
2. Landmark model
3. Recognition/embedding model
4. Face swap model
5. Content-safety gate

Optional:
6. Enhancer (GPEN)

This list must be checked against the exact pinned ncnn manifest and runtime before it is made authoritative. Model sizes and total storage should be displayed only after they are verified from the immutable catalog. If the catalog cannot be authenticated, model downloads must remain disabled.

## Acceptance tests

- [ ] Catalog accepts only known pinned model IDs and revisions.
- [ ] Missing license or hash causes rejection.
- [ ] A model file is never loaded until its SHA-256 and size are verified.
- [ ] Required-model status is accurate after process death/reboot.
- [ ] Invalid files are not silently used.
- [ ] Delete action unloads model/pipeline before file removal.
- [ ] Deleting optional enhancer does not block base swap.
- [ ] Deleting any required model blocks processing and explains how to restore it.
- [ ] Download cancellation cleans staging files but preserves any existing valid model.
- [ ] Repeated downloads do not duplicate files.
- [ ] Low-storage conditions fail safely without corrupting existing models.
- [ ] Offline mode performs no network access during processing.
- [ ] No model data is uploaded, and model-management logs contain no sensitive media details.

## Implementation order

1. Extract exact model filenames, model pairings, hashes, sizes, and licenses from the pinned immutable upstream catalog and source.
2. Review and approve a static catalog in the derivative source.
3. Implement downloader integrity/host validation using the preceding security design.
4. Implement model state and private storage manager.
5. Add UI only after catalog and storage state logic exist.
6. Test cancellation, disk-full, corrupt model, process death, upgrades, and offline mode.
7. Verify on target device and report measured storage use; do not estimate sizes in release UI.

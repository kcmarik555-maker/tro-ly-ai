# MediaTek-only dispatcher and JNI change plan

Target: `AbrahamPaulJ/facefusion-mobile`
Pinned upstream: `afe1467e4c50c05c401283caedd3795d9d2d88d1`

This document records the required code changes identified from the pinned upstream. It is **not an apply-ready patch** and does not claim that the changes compile.

## Dispatcher: `work/android/app/src/main/cpp/ffnn.cpp`

Under `FF_MEDIATEK_ONLY`:

1. Do not include `ffqnn.h` or declare the QNN adapter functions.
2. Initialize `g_active` as `Backend::Ncnn`.
3. Map `Backend::Auto` directly to `Backend::Ncnn`.
4. Reject an explicit `Backend::Qnn` request with `g_ready=false`; do not silently redirect it.
5. Compile out every QNN branch in `init`, `open`, `release`, `execute`, shape/name queries, `lastError`, `deviceInfo`, `variantChain`, `variantPresent`, `useVariant`, and `variant`.
6. Keep the existing dual-backend behavior unchanged when the macro is absent.

The companion draft fragment is `0002-mediatek-ncnn-dispatcher-draft.patch`. Its abbreviated hunks are review notes, **not valid git-apply input**.

## JNI: `work/android/app/src/main/cpp/ffjni.cpp`

- Put `#include "ffqnn.h"` behind `#ifndef FF_MEDIATEK_ONLY`.
- `NativePipe_probeTier`: MediaTek branch returns `"ncnn"` (or a clear unsupported value only if Kotlin contract requires it); it must not attempt to load QNN.
- `NativePipe_probeTierChain`: retain the ncnn seam path; compile out the QNN fallback and return the ncnn variant chain. If ncnn initialization fails, return an empty string and expose a useful error rather than inventing a Qualcomm tier.
- `NativePipe_probeFp16`: return `"unknown"` for MediaTek; do not call QNN canary code.
- `NativePipe_probeDeviceInfo`: report `backend=ncnn` and the Vulkan availability from `ffnn::deviceInfo(Backend::Ncnn)`; report no QNN arch/VTCM/SOC fields.
- `NativePipe_probeBackend`: the dispatcher Auto path should report `"ncnn"`; keep this JNI method backend-neutral.
- Search the entire translation unit after editing for `ffqnn::` and ensure every remaining occurrence is excluded from MediaTek compilation.

## Required verification before calling it a buildable patch

1. Apply both source changes to a clean checkout of the pinned upstream SHA.
2. Configure Android CMake with `-DFF_MEDIATEK_ONLY=ON -DFF_NCNN=ON` and the staged ncnn directory.
3. Build `arm64-v8a` with the pinned NDK; verify there are no unresolved QNN symbols or QNN headers.
4. Build the ordinary non-MediaTek variant too, ensuring Qualcomm support was not regressed.
5. Inspect the produced APK and native libraries; static string/ZIP scans are only a preliminary check.
6. Run functional image and video tests on the target Mali-G77 device, including CPU-only fallback and Vulkan correctness.

Until all six steps pass, this remains an integration design, not an APK or a tested port.

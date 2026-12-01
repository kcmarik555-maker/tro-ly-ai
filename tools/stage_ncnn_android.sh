#!/usr/bin/env bash
# Stage an already-built ncnn Android ARM64 static build for the app's CMake.
# This script does NOT build ncnn. Build it with the Android NDK first, then run here.
#
# Usage:
#   NCNN_ROOT=/path/to/ncnn NCNN_BUILD=/path/to/ncnn/build-android-vulkan \
#     DEST="$PWD/app/src/main/cpp/ncnn" bash tools/stage_ncnn_android.sh
#
# The destination is generated output and should remain gitignored.
set -euo pipefail

NCNN_ROOT="${NCNN_ROOT:-$HOME/ncnn}"
NCNN_BUILD="${NCNN_BUILD:-$NCNN_ROOT/build-android-vulkan}"
DEST="${DEST:-$(cd "$(dirname "$0")/.." && pwd)/app/src/main/cpp/ncnn}"

required=(
  "$NCNN_BUILD/src/libncnn.a"
  "$NCNN_ROOT/src/net.h"
  "$NCNN_BUILD/src/platform.h"
)
for file in "${required[@]}"; do
  if [[ ! -f "$file" ]]; then
    echo "ERROR: required file not found: $file" >&2
    echo "Build ncnn for Android arm64-v8a before staging; this script only copies artifacts." >&2
    exit 2
  fi
done

mkdir -p "$DEST/lib" "$DEST/include"
cp "$NCNN_BUILD/src/libncnn.a" "$DEST/lib/"

# Optional static dependencies emitted by ncnn's Vulkan/glslang build.
for archive in \
  glslang/glslang/libglslang.a \
  glslang/glslang/libMachineIndependent.a \
  glslang/glslang/libGenericCodeGen.a \
  glslang/glslang/OSDependent/Unix/libOSDependent.a \
  glslang/SPIRV/libSPIRV.a \
  glslang/glslang/libglslang-default-resource-limits.a; do
  if [[ -f "$NCNN_BUILD/$archive" ]]; then
    cp "$NCNN_BUILD/$archive" "$DEST/lib/"
  fi
done

# Public source headers plus generated build headers are both required.
cp "$NCNN_ROOT"/src/*.h "$DEST/include/"
cp "$NCNN_BUILD"/src/*.h "$DEST/include/"

{
  echo "source_root=$NCNN_ROOT"
  echo "source_commit=$(git -C "$NCNN_ROOT" rev-parse HEAD 2>/dev/null || echo unknown)"
  echo "build_dir=$NCNN_BUILD"
  echo "staged_utc=$(date -u +%Y-%m-%dT%H:%M:%SZ)"
  if [[ -f "$NCNN_BUILD/CMakeCache.txt" ]]; then
    grep -E '^(NCNN_(VULKAN|SIMPLEVK|OPENMP|THREADS|SHARED_LIB|INT8|BF16)|ANDROID_(ABI|PLATFORM)|CMAKE_TOOLCHAIN_FILE)' \
      "$NCNN_BUILD/CMakeCache.txt" || true
  fi
} > "$DEST/STAGED.txt"

echo "Staged ncnn artifacts to: $DEST"
du -sh "$DEST"
echo "Verify STAGED.txt shows ANDROID_ABI=arm64-v8a before building the app."

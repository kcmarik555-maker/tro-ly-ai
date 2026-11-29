# Trợ lý AI Offline

Android ARM64 app using llama.cpp with a user-selected GGUF model.

## Build APK

GitHub Actions workflow: **Build Offline APK**.

The workflow installs JDK 17, Android SDK, NDK 27.2.12479018 and CMake 3.22.1, then runs:

```bash
gradle --no-daemon :app:assembleDebug
```

Download `app-debug.apk` from the workflow run's Artifacts.

## Run

1. Install the APK on an ARM64 Android phone.
2. Download a compatible GGUF model separately (the model is not bundled in the APK).
3. Open the app and choose the GGUF file.
4. Wait for the model to load, then chat offline.

The first native build fetches the pinned llama.cpp revision from the upstream repository. The app currently targets CPU inference and arm64-v8a only.

## Current limitations

- This is an early test build; performance and model compatibility must be verified on a physical device.
- The selected GGUF is copied into app-private storage and can consume several GB.
- The model is not fine-tuned by chat history; the app stores a small local conversation history for context.

CI validation: this branch is built by the Android APK workflow on pull requests.

Build pipeline update: Android SDK setup installs published SDK packages directly and avoids the removed legacy `tools` package.

License acceptance in CI is now handled with a non-interactive stdin pipeline before SDK package installation.

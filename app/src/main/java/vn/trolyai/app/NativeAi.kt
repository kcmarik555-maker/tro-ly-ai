package vn.trolyai.app

/**
 * JNI access to the bundled llama.cpp runtime.
 * Model loading and token generation are added in the next implementation stage.
 */
object NativeAi {
    val isAvailable: Boolean

    init {
        isAvailable = try {
            System.loadLibrary("trolyai_native")
            true
        } catch (_: UnsatisfiedLinkError) {
            false
        }
    }

    external fun runtimeInfo(): String
    external fun releaseBackend()
}

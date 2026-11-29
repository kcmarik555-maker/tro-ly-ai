package vn.trolyai.app

import java.io.File

/** JNI bridge to llama.cpp. Model files are GGUF and remain on device. */
object NativeAi {
    @Volatile private var loaded = false
    @Volatile private var loadedContext = 0
    @Volatile private var loadedPath: String? = null
    @Volatile private var visionSignature: String? = null
    val hasLoadedModel: Boolean get() = loaded
    val loadedContextSize: Int get() = loadedContext
    val isAvailable: Boolean = try { System.loadLibrary("trolyai_native"); true } catch (_: Throwable) { false }
    private external fun loadModelNative(path: String, contextSize: Int, threads: Int): String
    private external fun generateNative(prompt: String, maxTokens: Int, temperature: Float): String
    private external fun loadVisionModelNative(mmprojPath: String): String
    private external fun generateWithImagesNative(prompt: String, images: Array<ByteArray>, maxTokens: Int, temperature: Float): String
    private external fun resetCancellationNative()
    private external fun cancelGenerationNative()
    private external fun releaseBackendNative()
    private external fun runtimeInfoNative(libraryDir: String): String
    private external fun modelInfoNative(): String

    @Synchronized fun loadModel(path: String, contextSize: Int = 1024, threads: Int = 2): String {
        check(isAvailable) { "Thiếu thư viện AI ngoại tuyến" }
        val result = loadModelNative(path, contextSize, threads)
        loaded = result.contains("thành công", true)
        loadedContext = if (loaded) contextSize else 0
        loadedPath = if (loaded) path else null
        visionSignature = null
        return result
    }

    @Synchronized fun generate(prompt: String, maxTokens: Int = 512, temperature: Float = 0.7f): String {
        check(loaded) { "Bạn cần nạp mô hình GGUF trước" }
        // Cancellation is reset by the task owner before loading/preparing the model.
        // Never reset here: Stop may have been pressed while the model was loading.
        val result = generateNative(prompt, maxTokens, temperature)
        if (result.startsWith("Lỗi:")) {
            throw IllegalStateException(result.removePrefix("Lỗi:").trim())
        }
        return result
    }

    @Synchronized fun loadVisionModel(mmprojPath: String): String {
        check(loaded) { "Hãy nạp mô hình GGUF chính trước" }
        val file = File(mmprojPath)
        check(file.isFile) { "Không tìm thấy tệp mmproj đã chọn" }
        val signature = "${file.absolutePath}:${file.length()}:${file.lastModified()}"
        if (visionSignature == signature) return "Đã nạp mmproj vision sẵn sàng."
        val result = loadVisionModelNative(file.absolutePath)
        if (!result.contains("thành công", true)) {
            visionSignature = null
            throw IllegalStateException(result.removePrefix("Lỗi:").trim())
        }
        visionSignature = signature
        return result
    }

    @Synchronized fun generateWithImages(prompt: String, images: Array<ByteArray>, maxTokens: Int = 128, temperature: Float = 0.7f): String {
        check(loaded) { "Bạn cần nạp mô hình GGUF trước" }
        check(visionSignature != null) { "Hãy nạp mmproj vision trước" }
        val result = generateWithImagesNative(prompt, images, maxTokens, temperature)
        if (result.startsWith("Lỗi:")) throw IllegalStateException(result.removePrefix("Lỗi:").trim())
        return result
    }

    fun prepareGeneration() { if (isAvailable) resetCancellationNative() }
    fun cancelGeneration() { if (isAvailable) cancelGenerationNative() }
    fun runtimeInfo(libraryDir: String): String { check(isAvailable); return runtimeInfoNative(libraryDir) }
    @Synchronized fun modelInfo(): String { check(isAvailable); return modelInfoNative() }
    @Synchronized fun releaseBackend() {
        if (isAvailable) releaseBackendNative()
        loaded = false
        loadedContext = 0
        loadedPath = null
        visionSignature = null
    }
}

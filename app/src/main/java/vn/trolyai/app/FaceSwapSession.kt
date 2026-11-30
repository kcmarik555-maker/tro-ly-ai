package vn.trolyai.app

/**
 * Typed contract for the first on-device face-swap workflow.
 *
 * This is deliberately a state/validation layer only. It does not claim that
 * the upstream face-swap models or native inference pipeline are integrated.
 */
internal object FaceSwapSession {
    enum class Mode { AUTO, CPU, VULKAN }
    enum class Stage {
        IDLE, VALIDATING, LOADING_MODELS, DETECTING, ALIGNING,
        SWAPPING, BLENDING, SAVING, COMPLETE, CANCELLED, FAILED
    }

    data class Request(
        val sourceImagePath: String,
        val targetImagePath: String,
        val mode: Mode = Mode.AUTO
    )

    data class Snapshot(
        val stage: Stage,
        val message: String,
        val progressPercent: Int,
        val outputPath: String? = null
    )

    sealed class Validation {
        data class Valid(val request: Request) : Validation()
        data class Invalid(val reason: String) : Validation()
    }

    fun validate(request: Request): Validation {
        if (request.sourceImagePath.isBlank()) {
            return Validation.Invalid("Chưa chọn ảnh khuôn mặt nguồn.")
        }
        if (request.targetImagePath.isBlank()) {
            return Validation.Invalid("Chưa chọn ảnh đích.")
        }
        val source = java.io.File(request.sourceImagePath)
        val target = java.io.File(request.targetImagePath)
        if (!source.isFile || !source.canRead()) {
            return Validation.Invalid("Không thể đọc ảnh khuôn mặt nguồn.")
        }
        if (!target.isFile || !target.canRead()) {
            return Validation.Invalid("Không thể đọc ảnh đích.")
        }
        if (source.length() <= 0L || target.length() <= 0L) {
            return Validation.Invalid("Tệp ảnh rỗng hoặc không hợp lệ.")
        }
        // A conservative import cap prevents accidental huge-file memory pressure.
        val maxBytes = 50L * 1024L * 1024L
        if (source.length() > maxBytes || target.length() > maxBytes) {
            return Validation.Invalid("Ảnh vượt quá giới hạn 50 MB.")
        }
        return Validation.Valid(request)
    }

    fun initialSnapshot() = Snapshot(
        stage = Stage.IDLE,
        message = "Chưa bắt đầu xử lý.",
        progressPercent = 0
    )

    /** UI can display a truthful unavailable state until the real engine is wired. */
    fun engineUnavailable() = Snapshot(
        stage = Stage.FAILED,
        message = "Bộ máy Face Swap chưa được tích hợp trong phiên bản này.",
        progressPercent = 0
    )
}

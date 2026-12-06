package vn.trolyai.app

/**
 * Combines the geometric Face Mesh alpha with FaceOcc visible-face logits.
 *
 * Face Mesh supplies a stable face-shaped support region; FaceOcc suppresses
 * pixels that its model classifies as non-visible face (for example, regions
 * hidden by hands or other occluders). A strict logit > 0 gate follows the
 * upstream FaceOcc foreground rule, while sigmoid confidence softens the
 * remaining alpha instead of introducing a second hard edge.
 *
 * This pure adapter is not wired into video until the pinned ONNX model passes
 * numerical parity and device validation.
 */
internal object FaceOccMaskRefiner {
    const val PIXELS = FaceOccPostprocessor.MASK_ELEMENTS

    fun refineAlpha(
        faceMeshAlpha: ByteArray,
        visibleFaceLogits: FloatArray
    ): ByteArray {
        require(faceMeshAlpha.size == PIXELS) {
            "Mặt nạ Face Mesh phải có kích thước 256×256."
        }
        require(visibleFaceLogits.size == PIXELS) {
            "FaceOcc phải trả về đúng 256×256 logits."
        }
        val result = ByteArray(PIXELS)
        for (index in 0 until PIXELS) {
            val logit = visibleFaceLogits[index]
            require(logit.isFinite()) { "FaceOcc logits chứa giá trị không hữu hạn." }
            val meshAlpha = faceMeshAlpha[index].toInt() and 0xff
            if (meshAlpha == 0 || logit <= 0f) continue
            val confidence = if (logit >= 0f) {
                (1.0 / (1.0 + kotlin.math.exp(-logit.toDouble())))
            } else {
                val e = kotlin.math.exp(logit.toDouble())
                e / (1.0 + e)
            }
            result[index] = (meshAlpha * confidence + 0.5).toInt()
                .coerceIn(0, 255).toByte()
        }
        return result
    }
}

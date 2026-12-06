package vn.trolyai.app

/**
 * Experimental FaceOcc output contract.
 *
 * The canonical model emits one-channel logits for a 256x256 visible-face
 * mask. A logit of zero corresponds to probability 0.5. This class only
 * converts model output; temporal stabilization and edge feathering belong
 * to later, separately validated compositor stages.
 */
internal object FaceOccPostprocessor {
    const val MASK_SIZE = 256
    const val MASK_ELEMENTS = MASK_SIZE * MASK_SIZE

    fun probabilitiesFromLogits(logits: FloatArray): FloatArray {
        require(logits.size == MASK_ELEMENTS) {
            "FaceOcc phải trả về đúng 256×256 logits."
        }
        val probabilities = FloatArray(MASK_ELEMENTS)
        logits.forEachIndexed { index, logit ->
            require(logit.isFinite()) { "FaceOcc logits chứa giá trị không hữu hạn." }
            probabilities[index] = sigmoid(logit)
        }
        return probabilities
    }

    fun visibleMaskFromLogits(
        logits: FloatArray,
        probabilityThreshold: Float = 0.5f
    ): ByteArray {
        require(logits.size == MASK_ELEMENTS) {
            "FaceOcc phải trả về đúng 256×256 logits."
        }
        require(probabilityThreshold.isFinite() && probabilityThreshold in 0f..1f) {
            "Ngưỡng mặt nạ FaceOcc phải nằm trong khoảng [0, 1]."
        }
        // Compare in logit space. Converting tiny positive logits to Float
        // probabilities can round them to exactly 0.5f and violate the
        // canonical strict logit > 0 decision at the boundary.
        val logitThreshold = when (probabilityThreshold) {
            0f -> Double.NEGATIVE_INFINITY
            1f -> Double.POSITIVE_INFINITY
            else -> kotlin.math.ln(probabilityThreshold.toDouble()) -
                kotlin.math.ln1p(-probabilityThreshold.toDouble())
        }
        return ByteArray(MASK_ELEMENTS) { index ->
            val logit = logits[index]
            require(logit.isFinite()) { "FaceOcc logits chứa giá trị không hữu hạn." }
            if (logit.toDouble() > logitThreshold) 0xff.toByte() else 0
        }
    }

    private fun sigmoid(value: Float): Float =
        if (value >= 0f) {
            (1.0 / (1.0 + kotlin.math.exp(-value.toDouble()))).toFloat()
        } else {
            val exponential = kotlin.math.exp(value.toDouble())
            (exponential / (1.0 + exponential)).toFloat()
        }
}
